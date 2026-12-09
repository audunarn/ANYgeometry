"""R4 default route, inventory A5: ``_rectangular_cylinder`` decides on exact station charts, not on ``_angle_on_sweep``.

The legacy decision read the float chart ``MaterialDomain.uv`` whose angle snaps to the start within
64 eps and wraps by rounded ``%``; the side test ``<= tolerance`` was therefore decided by the snap whenever the
tolerance was below that band. Ordinary tolerances give the same answer as before.
"""
from __future__ import annotations

import math

import pytest

from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import _rectangular_cylinder
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cylinder


def _split():
    return pytest.raises(TrimMembershipRefusal, match="split into several pieces")


def _rectangle(start=0.3, sweep=math.pi, radius=2., height=3.):
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, start, sweep)

    def point(fraction, z):
        angle = start+fraction*sweep
        return radius*math.cos(angle), radius*math.sin(angle), z

    def arc(z):
        u = (radius*math.cos(start), radius*math.sin(start), 0.)
        v = (-radius*math.sin(start), radius*math.cos(start), 0.)
        return EllipticArc((0., 0., z), u, v, 0., sweep)

    loop = (ArrangementPath(arc(0.)), ArrangementPath(LinePath(point(1, 0.), point(1, height))),
            ArrangementPath(arc(height).subcurve(1., 0.)), ArrangementPath(LinePath(point(0, height), point(0, 0.))))
    return MaterialDomain(7, support, (loop,))


@pytest.mark.parametrize("start", [0., .3, 1., -2.5, 3.1, 5.9])
@pytest.mark.parametrize("sweep", [math.pi/2, math.pi, 1., 4., 6.])
@pytest.mark.parametrize("tolerance", [1e-9, 1e-13])
def test_ordinary_tolerances_keep_the_rectangle_verdict(start, sweep, tolerance):
    assert _rectangular_cylinder(_rectangle(start, sweep), tolerance) is True


@pytest.mark.parametrize("tolerance", [1e-19, 1e-30])
def test_a_tolerance_below_the_angle_snap_is_not_decided_by_the_snap(tolerance):
    """The stored boundary points deviate from the chart sides by about 1e-17 in chart units. The legacy
    ``_angle_on_sweep`` snap (64 eps ~ 1.4e-14) moved them onto the side and answered True; the exact chart
    says they are not within the tolerance."""
    assert _rectangular_cylinder(_rectangle(5.9, 1., 1.), tolerance) is False


def test_an_arc_that_starts_just_before_a_nearly_full_chart_keeps_one_chart_copy():
    """Codex review of A5: both ends of a cap arc are lifted separately; with a 1.5e-13 gap in the chart the
    start (8e-14 before the chart start) lands on the other copy. The arc's own sweep re-anchors it."""
    sweep, before = math.tau-1.5e-13, -8e-14
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 3., 0., sweep)

    def point(angle, z):
        return 2.*math.cos(angle), 2.*math.sin(angle), z

    def arc(z):
        u, v = (2.*math.cos(before), 2.*math.sin(before), 0.), (-2.*math.sin(before), 2.*math.cos(before), 0.)
        return EllipticArc((0., 0., z), u, v, 0., sweep-before)

    loop = (ArrangementPath(arc(0.)), ArrangementPath(LinePath(point(sweep, 0.), point(sweep, 3.))),
            ArrangementPath(arc(3.).subcurve(1., 0.)), ArrangementPath(LinePath(point(0., 3.), point(0., 0.))))
    assert _rectangular_cylinder(MaterialDomain(5, support, (loop,)), 1e-9) is True


def test_a_definite_shape_rejection_is_not_turned_into_a_station_refusal():
    """Codex review of A5: an arc subclass the station binder does not know, on a tilted plane, is rejected by
    the shape checks before any station is bound (a False, not a refusal)."""
    class Arc(EllipticArc):
        pass

    domain = _rectangle()
    first, *rest = domain.boundaries[0]
    tilted = Arc((0., 0., 0.), (2., 0., 0.), (0., 2., 1.), 0., 1.)
    loop = (ArrangementPath(tilted), *rest)
    assert _rectangular_cylinder(MaterialDomain(7, domain.support, (loop,)), 1e-9) is False


def test_an_off_centre_cap_arc_within_the_shape_tolerance_keeps_the_verdict():
    """Codex review of the A5 fixes: caps shifted 5e-8 off the axis (inside tolerance 1e-7) change the azimuth
    advance by far less than a period, so no chart copy is changed and the rectangle is still admitted."""
    start, sweep, shift = .2, 1., 5e-8
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., start, sweep)

    def point(fraction, z):
        angle = start+fraction*sweep
        return math.cos(angle), math.sin(angle), z

    def arc(z):
        u, v = (math.cos(start), math.sin(start), 0.), (-math.sin(start), math.cos(start), 0.)
        towards = start+.5*sweep
        return EllipticArc((shift*math.cos(towards), shift*math.sin(towards), z), u, v, 0., sweep)

    loop = (ArrangementPath(arc(0.)), ArrangementPath(LinePath(point(1, 0.), point(1, 1.))),
            ArrangementPath(arc(1.).subcurve(1., 0.)), ArrangementPath(LinePath(point(0, 1.), point(0, 0.))))
    assert _rectangular_cylinder(MaterialDomain(5, support, (loop,)), 1e-7) is True


def test_a_tolerance_coarser_than_the_arc_radius_is_a_refusal_not_a_guess():
    """Codex re-review (medium): with a tiny sweep and a tolerance above the radius the arc's parameter sweep is no
    azimuth advance at all; the copy test must refuse instead of measuring a meaningless shift."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    radius, start, sweep = 1e-8/math.sqrt(2.), -2.5e-5, 1e-4
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, 1., start, sweep)
    arc = EllipticArc((1e-8*(1-1e-11), 0., 0.), (1e-8/math.sqrt(2.), 1e-20, 0.), (1e-8/math.sqrt(2.), -1e-20, 0.),
                      5*math.pi/4-1e-5, 2e-5)
    sides = (ArrangementPath(LinePath((radius, 0., 0.), (radius, 0., 1.))),)
    domain = MaterialDomain(5, support, ((ArrangementPath(arc), *sides),))
    with pytest.raises(TrimMembershipRefusal):
        _rectangular_cylinder(domain, 1e-7)


def test_a_skew_cap_ellipse_is_not_a_circle():
    """Codex re-review #4 (medium): basis vectors (1, e, 0) and (1, -e, 0) have radius-length norms but are not
    perpendicular; the arc leaves the cylinder (midpoint radius sqrt 2). It must not be admitted as a cap."""
    e = 1e-4
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., -math.atan(e), 2*math.atan(e))
    norm = math.sqrt(1+e*e)
    u, v = (1./norm, e/norm, 0.), (1./norm, -e/norm, 0.)

    def arc(z):
        return EllipticArc((0., 0., z), u, v, 0., math.pi/2)

    def line(angle, z0, z1):
        return LinePath((math.cos(angle), math.sin(angle), z0), (math.cos(angle), math.sin(angle), z1))

    edge = math.atan(e)
    loop = (ArrangementPath(arc(0.)), ArrangementPath(line(edge, 0., 1.)),
            ArrangementPath(arc(1.).subcurve(1., 0.)), ArrangementPath(line(-edge, 1., 0.)))
    assert _rectangular_cylinder(MaterialDomain(5, support, (loop,)), 1e-7) is False



@pytest.mark.parametrize("start", [.3, 0., -1., 2.])
@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_a_full_turn_rectangle_is_a_rectangle_whichever_copy_its_seam_rulings_are_lifted_to(start, sweep):
    """Both seam rulings of a full turn are one ray: the exact lift may put both at u = 0, which left u = 1
    uncovered (``_rectangle(.3, -tau)`` was False on the branch; cb7869c was inconsistent: False for some starts)."""
    assert _rectangular_cylinder(_rectangle(start, sweep), 1e-9) is True


def test_a_tolerance_above_a_sixteenth_of_the_radius_is_a_documented_refusal():
    """Owner decision 2026-12-09 (changed result vs cb7869c, which answered True): with the radius below 16
    tolerances the copy bound is not defined, so the cap test refuses; just below the line it still answers."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    assert _rectangular_cylinder(_rectangle(.3, 1., 1., 1.), .06) is True
    with pytest.raises(TrimMembershipRefusal):
        _rectangular_cylinder(_rectangle(.3, 1., 1., 1.), .07)


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_a_full_turn_loop_without_its_closing_ruling_is_not_a_rectangle(sweep):
    """Codex #8: the two seam rulings are pooled, so the pool must cover the axis twice; one ruling is not a
    closed rectangle."""
    domain = _rectangle(.3, sweep)
    open_loop = MaterialDomain(domain.face_id, domain.support, (domain.boundaries[0][:3],))
    assert _rectangular_cylinder(open_loop, 1e-9) is False


def test_a_full_turn_rectangle_with_a_split_seam_ruling_refuses():
    """Owner decision C (2026-12-09): a split seam traversal is a typed refusal (was True on the branch)."""
    domain = _rectangle(.3, math.tau, 2., 3.)
    arc0, up, arc1, down = domain.boundaries[0]
    start, end = up.curve.start, up.curve.end
    middle = tuple((a+b)/2 for a, b in zip(start, end))
    loop = (arc0, ArrangementPath(LinePath(start, middle)), ArrangementPath(LinePath(middle, end)), arc1, down)
    with _split():
        _rectangular_cylinder(MaterialDomain(domain.face_id, domain.support, (loop,)), 1e-9)


# --- A5 full-turn counterexamples (Codex, 2026-12-09; handover R4-A5-FULLTURN-HANDOVER-20261209.md). The expected
# --- answers come from the exact construction, not from main: a full turn's seam is ONE line traversed twice.

def _full_turn(up, down, radius=2., height=10., start=0.):
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, start, math.tau)

    def arc(z):
        u = (radius*math.cos(start), radius*math.sin(start), 0.)
        v = (-radius*math.sin(start), radius*math.cos(start), 0.)
        return EllipticArc((0., 0., z), u, v, 0., math.tau)

    loop = (ArrangementPath(arc(0.)), *(ArrangementPath(LinePath(*piece)) for piece in up),
            ArrangementPath(arc(height).subcurve(1., 0.)), *(ArrangementPath(LinePath(*piece)) for piece in down))
    return MaterialDomain(11, support, (loop,))


def _seam(z, radius=2.):
    return (radius, 0., z)


def test_full_turn_split_seam_rulings_with_different_cuts_refuse():
    """(i) one seam traversal split 0->4->7->10, the other 10->3->0, every point exactly on the seam (angle 0 =
    the chart start, rulings parallel to the axis): both traversals cover the axis, so it is a rectangle. A greedy
    first chain (0-4, then 3-10) strands the second (False on 368d73b); f56c45a also answers False (wrong): every
    piece lifts to u = 0 and side u = 1 is left uncovered. Owner decision C (2026-12-09): split seam traversals
    are a typed refusal (per-piece tolerance decisions are not stable under splitting, Codex A5 round 2)."""
    up = [(_seam(0.), _seam(4.)), (_seam(4.), _seam(7.)), (_seam(7.), _seam(10.))]
    down = [(_seam(10.), _seam(3.)), (_seam(3.), _seam(0.))]
    with _split():
        _rectangular_cylinder(_full_turn(up, down), 1e-9)


def test_a_seam_ruling_whose_endpoints_lift_to_opposite_copies_is_a_rectangle():
    """(ii) the ascending ruling (2, 1e-10, 0) -> (2, -2e-10, 10) is within the seam band at both ends, but the
    centred lift puts one end near u = 0 and the other near u = 1; u = 0 and u = 1 are one ray, so the ruling is
    on the seam (the whole ruling is within 2e-10 of the seam line, tolerance 1e-9)."""
    up = [((2., 1e-10, 0.), (2., -2e-10, 10.))]
    down = [(_seam(10.), _seam(0.))]
    assert _rectangular_cylinder(_full_turn(up, down), 1e-9) is True


def test_a_full_turn_rectangle_with_a_negative_sweep_start_03_is_a_rectangle():
    assert _rectangular_cylinder(_rectangle(.3, -math.tau), 1e-9) is True


@pytest.mark.parametrize("up, down", [
    ([(_seam(0.), _seam(6.))], [(_seam(10.), _seam(4.))]),                             # overlapping partial rulings
    ([(_seam(0.), _seam(5.))], [(_seam(10.), _seam(5.))]),                             # abutting: one cover only
    ([(_seam(0.), _seam(10.))], [(_seam(11.), _seam(0.))]),                            # reaches past the top
])
def test_full_turn_seam_rulings_that_do_not_cover_the_axis_twice_are_not_a_rectangle(up, down):
    """Multiplicity, not chains: a point of the seam covered once (or a reach past the top) is no rectangle."""
    assert _rectangular_cylinder(_full_turn(up, down), 1e-9) is False


@pytest.mark.parametrize("up, down", [
    ([(_seam(7.), _seam(10.)), (_seam(0.), _seam(4.)), (_seam(4.), _seam(7.))],
     [(_seam(3.), _seam(0.)), (_seam(10.), _seam(3.))]),                               # any order
    ([(_seam(0.), _seam(4.)), (_seam(5.), _seam(10.))], [(_seam(10.), _seam(0.))]),    # one traversal has a gap
])
def test_full_turn_split_seam_rulings_refuse_whatever_their_order_or_gaps(up, down):
    """Owner decision C (2026-12-09)."""
    with _split():
        _rectangular_cylinder(_full_turn(up, down), 1e-9)


def test_a_full_turn_ruling_off_the_seam_is_not_a_rectangle():
    """The second ascending piece is parallel to the axis but a definite 1e-3 rad off the seam at both ends."""
    off = (2.*math.cos(1e-3), 2.*math.sin(1e-3))
    up = [((2., 0., 0.), (2., 0., 5.)), ((off[0], off[1], 5.), (off[0], off[1], 10.))]
    down = [(_seam(10.), _seam(0.))]
    assert _rectangular_cylinder(_full_turn(up, down), 1e-9) is False


# --- Codex A5 round 1 (2026-12-09): wrong True answers of the first multiplicity version.

def test_full_turn_seam_rulings_that_dip_below_the_bottom_cap_refuse():
    """The ascending traversal goes 0 -> -3 -> 0 before climbing: the boundary leaves the chart (v = -0.3)."""
    up = [(_seam(0.), _seam(-3.)), (_seam(-3.), _seam(0.)), (_seam(0.), _seam(4.)), (_seam(4.), _seam(7.)),
          (_seam(7.), _seam(10.))]
    down = [(_seam(10.), _seam(3.)), (_seam(3.), _seam(0.))]
    with _split():  # owner decision C (2026-12-09); False before decision C
        _rectangular_cylinder(_full_turn(up, down), 1e-9)


def test_full_turn_seam_rulings_that_retrace_a_stretch_refuse():
    """0 -> 4 -> 7 -> 6 -> 7 -> 10 covers (6, 7) three times with the other traversal four: exactly two needed."""
    up = [(_seam(0.), _seam(4.)), (_seam(4.), _seam(7.)), (_seam(7.), _seam(6.)), (_seam(6.), _seam(7.)),
          (_seam(7.), _seam(10.))]
    down = [(_seam(10.), _seam(3.)), (_seam(3.), _seam(0.))]
    with _split():  # owner decision C (2026-12-09); False before decision C
        _rectangular_cylinder(_full_turn(up, down), 1e-9)


def test_a_ruling_between_the_two_seam_rays_at_a_fine_tolerance_is_decided_in_length():
    """u = 1 (angle tau in binary64) and the seam copy u = P = 2 pi / tau are different rays 2.4e-16 rad apart.
    A straight piece from angle tau to angle 0 has interior points about 1e-17 chart units from every copy,
    more than the tolerance 1e-18 (a refusal while sides were compared in chart units). Owner decision 22: in length
    the two seam lines are R * 2.4e-16 = 6e-20 apart and the ruling is within the tolerance of both: the unsplit
    form is a rectangle; the split form is a seam traversal in several pieces (decision C)."""
    radius = 1/4096

    def at(z, angle):
        return radius*math.cos(angle), radius*math.sin(angle), z

    up = [(at(0., math.tau), at(.5, 0.)), (at(.5, 0.), at(1., math.tau))]
    down = [(at(1., 0.), at(0., 0.))]
    with pytest.raises(TrimMembershipRefusal):  # owner decision C: split and mixed rays refuse (False before C)
        _rectangular_cylinder(_full_turn(up, down, radius=radius, height=1.), 1e-18)
    assert _rectangular_cylinder(_full_turn([(at(0., math.tau), at(1., 0.))], down, radius=radius, height=1.),
                                 1e-18) is True


# --- Codex A5 round 2 (2026-12-09), owner decision C: both repros refuse.

@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
def test_a_retrace_split_into_tolerance_long_pieces_refuses(sweep):
    """Up 0 -> .4 -> .5 -> .5+4t -> .5 -> .5+4t -> 1 with each pass of [.5, .5+4t] in t-long pieces, down 1 -> .3 -> 0:
    the round-2 multiplicity scan accepted it (each junction overlap within tolerance); a split seam refuses."""
    t, height = 2.**-20, 1.
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., height, 0., sweep)
    stations = [0., .4, .5, *(.5+k*t for k in range(1, 5)), *(.5+k*t for k in range(3, -1, -1)),
                *(.5+k*t for k in range(1, 5)), 1.]
    up = list(zip(stations, stations[1:]))
    down = [(1., .3), (.3, 0.)]

    def arc(z):
        return EllipticArc((0., 0., z), (2., 0., 0.), (0., 2., 0.), 0., sweep)

    loop = (ArrangementPath(arc(0.)), *(ArrangementPath(LinePath(_seam(a), _seam(b))) for a, b in up),
            ArrangementPath(arc(height).subcurve(1., 0.)),
            *(ArrangementPath(LinePath(_seam(a), _seam(b))) for a, b in down))
    with _split():
        _rectangular_cylinder(MaterialDomain(11, support, (loop,)), t)


@pytest.mark.parametrize("extra", [False, True])
def test_collinear_vertices_inside_overlapping_seam_bands_do_not_change_the_answer(extra):
    """r = 2**-12, tolerance 3e-17, ascending (z, y) (0, y0) -> (.5, 0) -> (1, y0), y0 = -9*2**-67: False as written
    and True with exactly collinear extra vertices on the round-2 code. Both forms
    are typed refusals (owner decision C): split seam, and piece ends near different seam rays."""
    radius, y0 = 2.**-12, -9*2.**-67

    def at(z, y):
        return radius, y, z

    stations = [(0., y0), (.5, 0.), (1., y0)]
    if extra:
        stations = [(0., y0), (3/16, 5*y0/8), (.5, 0.), (13/16, 5*y0/8), (1., y0)]
    up = [(at(*a), at(*b)) for a, b in zip(stations, stations[1:])]
    down = [(at(1., 0.), at(0., 0.))]
    with pytest.raises(TrimMembershipRefusal):
        _rectangular_cylinder(_full_turn(up, down, radius=radius, height=1.), 3e-17)


# --- Codex review of decision C (2026-12-09), pre-existing finding 1: caps were checked for coverage, not multiplicity.

def _cap_pieces(angles, z=0.):
    pieces = []
    for a, b in zip(angles, angles[1:]):
        pieces.append(ArrangementPath(EllipticArc((0., 0., z), (2., 0., 0.), (0., 2., 0.), a, b-a)))
    return tuple(pieces)


@pytest.mark.parametrize("split", [False, True])
def test_a_cap_traversed_three_times_over_a_stretch_is_not_a_rectangle(split):
    """Bottom cap 0 -> 2 -> p -> 2 -> tau, p = tau(1+4t): [2, tau] is traversed three times. Unsplit it was False;
    with a vertex x = tau(1+t/2) on both legs between 2 and p the last pieces wrap to the low chart copy and the
    coverage scan answered True (also on 368d73b). Owner decision C-cap (2026-12-09): a split full-turn cap is a
    typed refusal (False with the one-cover rule before C-cap)."""
    t = 1e-10
    p, x = math.tau*(1+4*t), math.tau*(1+t/2)
    angles = (0., 2., x, p, x, 2., math.tau) if split else (0., 2., p, 2., math.tau)
    _, up, top, down = _rectangle(0., math.tau).boundaries[0]
    domain = MaterialDomain(7, _rectangle(0., math.tau).support, ((*_cap_pieces(angles), up, top, down),))
    with pytest.raises(TrimMembershipRefusal, match="full turn cap is split"):
        _rectangular_cylinder(domain, t)


@pytest.mark.parametrize("sweep", [1., math.pi])
def test_a_partial_cap_that_retraces_is_not_a_rectangle(sweep):
    """The same class on a partial sweep: 0 -> .7 -> .3 -> 1 (in sweep fractions) covers [.3, .7] three times."""
    domain = _rectangle(0., sweep)
    _, up, top, down = domain.boundaries[0]
    angles = tuple(f*sweep for f in (0., .7, .3, 1.))
    assert _rectangular_cylinder(MaterialDomain(7, domain.support, ((*_cap_pieces(angles), up, top, down),)),
                                 1e-9) is False


def test_a_split_cap_without_retrace_is_still_a_rectangle():
    domain = _rectangle(0., 1.)
    _, up, top, down = domain.boundaries[0]
    angles = (0., .25, .5, .75, 1.)
    assert _rectangular_cylinder(MaterialDomain(7, domain.support, ((*_cap_pieces(angles), up, top, down),)),
                                 1e-9) is True


# --- Codex review of decision C, pre-existing finding 2: the shape checks were float norms at sub-ulp tolerances.

@pytest.mark.parametrize("sweep", [math.tau, 1.])
def test_the_cap_radius_check_is_exact_not_rounded(sweep):
    """_rectangle(2.5, *): the stored cap basis has exact radius error 9.67e-17 (float norm 1.9999999999999998, so the
    float check rejected it at 2e-16). _rectangle(2.0, *): exact error 4.21e-17, but the float norm rounds to 2.0 (the
    float check accepted it at 3e-17)."""
    from fractions import Fraction

    def radius_error(start):
        u = _rectangle(start, sweep).boundaries[0][0].curve.u_vector
        return abs(sum(Fraction(x)**2 for x in u) - 4)/4      # |r^2 - R^2|/(2R) ~ |r - R|

    assert radius_error(2.5) < Fraction(2e-16) and radius_error(2.0) > Fraction(3e-17)
    assert _rectangular_cylinder(_rectangle(2.5, sweep), 2e-16) is True
    assert _rectangular_cylinder(_rectangle(2.0, sweep), 3e-17) is False


# --- Codex review of (1)+(2) (2026-12-09).

def _off_centre_full_turn(sweep, split, reverse_pieces=False, t=1e-12, radius=.05, height=1.):
    """Caps centred t/2 off the axis, running from a = -sweep*t/4 through a full turn, optionally split at +-pi/2,
    +-3pi/2 (in the sweep's direction); seam rulings at angle 0."""
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, 0., sweep)
    a, sign = -sweep*t/4, math.copysign(1., sweep)
    angles = [a, *(sign*k*math.pi/2 for k in (1, 3) if split), a+sweep]

    def cap(z, back):
        pieces = [EllipticArc((t/2, 0., z), (radius, 0., 0.), (0., radius, 0.), p, q-p) for p, q in zip(angles, angles[1:])]
        if back:
            pieces = [piece.subcurve(1., 0.) for piece in reversed(pieces)]
        return [ArrangementPath(piece) for piece in pieces]

    seam = lambda z: (radius, 0., z)
    loop = (*cap(0., False), ArrangementPath(LinePath(seam(0.), seam(height))), *cap(height, True),
            ArrangementPath(LinePath(seam(height), seam(0.))))
    return MaterialDomain(13, support, (loop,))


@pytest.mark.parametrize("sweep", [math.tau, -math.tau])
@pytest.mark.parametrize("split", [False, True])
def test_split_off_centre_caps_keep_their_actual_azimuths(sweep, split):
    """Codex (introduced by the one-cover rule): an arc whose ends lift to different chart copies was re-anchored by
    its parameter sweep instead of a whole period; off centre that moved an end ~1.8 t below the side start and the
    start check rejected the valid split cap. Owner decision C-cap (2026-12-09): the split form refuses; the single
    arc is a rectangle."""
    if split:
        with pytest.raises(TrimMembershipRefusal, match="full turn cap is split"):
            _rectangular_cylinder(_off_centre_full_turn(sweep, split), 1e-12)
    else:
        assert _rectangular_cylinder(_off_centre_full_turn(sweep, split), 1e-12) is True


def _cap_side(stations, sweep=math.pi, radius=2., height=1.):
    """A partial rectangle whose bottom cap is the given chart-fraction pieces (gaps allowed between pieces)."""
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, 0., sweep)

    def at(f, z):
        return radius*math.cos(f*sweep), radius*math.sin(f*sweep), z

    bottom = [ArrangementPath(EllipticArc((0., 0., 0.), (radius, 0., 0.), (0., radius, 0.), p*sweep, (q-p)*sweep))
              for p, q in stations]
    top = ArrangementPath(EllipticArc((0., 0., height), (radius, 0., 0.), (0., radius, 0.), 0., sweep).subcurve(1., 0.))
    loop = (*bottom, ArrangementPath(LinePath(at(1., 0.), at(1., height))), top,
            ArrangementPath(LinePath(at(0., height), at(0., 0.))))
    return MaterialDomain(14, support, (loop,))


def test_gaps_within_the_tolerance_do_not_hide_a_retrace():
    """Codex (pre-existing): 0 -> .25 -> .25-1.5t -> .5, then resuming .75t after .5, .625 and .75: the retrace adds
    3t of length but the three gaps took 2.25t off the span, so the total-length excess read .75t. Gaps are
    measured and counted: missing and repeated measure each at most the tolerance."""
    t = 2.**-20
    g = .75*t
    stations = [(0., .25), (.25, .25-1.5*t), (.25-1.5*t, .5), (.5+g, .625), (.625+g, .75), (.75+g, 1.)]
    assert _rectangular_cylinder(_cap_side(stations), t) is False


def _ruling_side(pieces, t):
    """A partial rectangle (sweep 1, height 1) whose u = 1 ruling is the given axial pieces."""
    domain = _rectangle(0., 1., 2., 1.)
    bottom, up, top, down = domain.boundaries[0]
    x, y = up.curve.start[:2]
    rulings = [ArrangementPath(LinePath((x, y, a), (x, y, b))) for a, b in pieces]
    return _rectangular_cylinder(MaterialDomain(7, domain.support, ((bottom, *rulings, top, down),)), t)


def test_a_leading_gap_is_counted_once():
    """Codex review round 2: pieces [.75t, .5], [.5-.5t, 1] miss .75t and repeat .5t, both within t: True (the
    leading gap was counted in the repeated measure too and rejected it)."""
    t = 2.**-20
    assert _ruling_side([(.75*t, .5), (.5-.5*t, 1.)], t) is True


def test_a_piece_below_the_side_start_does_not_hide_a_repeat():
    """Codex review round 2: [-.75t, -.5t], [0, .35], [.35-.625t, .7], [.7-.625t, 1] repeat 1.25t: False."""
    t = 2.**-20
    assert _ruling_side([(-.75*t, -.5*t), (0., .35), (.35-.625*t, .7), (.7-.625*t, 1.)], t) is False


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("split", [False, True])
def test_side_ends_are_judged_per_end_not_summed(sign, split):
    """Codex review of C-cap: t = 2**-20, r = 1/8, sweep +-(tau - 2t), bottom cap centre moved by (0, -.65 t S r, 0):
    the cap covers about [-.65t, 1-.65t], each end within t. Delta anchoring puts the split form's first end at about
    +.65t; summing leading and trailing shortfalls (1.3t) rejected it. Side ends are checked per end; only internal
    gaps are summed. Owner decision 24 (2026-12-09): the split form has a piece lifted onto two chart copies and is a
    typed refusal; the single arc keeps True."""
    t, r = 2.**-20, 1/8
    sweep = sign*(math.tau-2*t)
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), r, 1., 0., sweep)

    def at(f, z):
        return r*math.cos(f*sweep), r*math.sin(f*sweep), z

    centre = (0., -.65*t*sweep*r, 0.)
    cuts = (0., sweep/2, sweep) if split else (0., sweep)
    bottom = [ArrangementPath(EllipticArc(centre, (r, 0., 0.), (0., r, 0.), a, b-a)) for a, b in zip(cuts, cuts[1:])]
    top = ArrangementPath(EllipticArc((0., 0., 1.), (r, 0., 0.), (0., r, 0.), 0., sweep).subcurve(1., 0.))
    loop = (*bottom, ArrangementPath(LinePath(at(1., 0.), at(1., 1.))), top, ArrangementPath(LinePath(at(0., 1.), at(0., 0.))))
    if split:
        with pytest.raises(TrimMembershipRefusal, match="piece lifted onto two chart copies"):
            _rectangular_cylinder(MaterialDomain(15, support, (loop,)), t)
    else:
        assert _rectangular_cylinder(MaterialDomain(15, support, (loop,)), t) is True


# --- Owner decision 24 (C-cap extension, 2026-12-09): Codex review of C-cap, round 2.

def _copy_split():
    return pytest.raises(TrimMembershipRefusal, match="piece lifted onto two chart copies")


def _nearly_full_partial(sign, pieces, t=2.**-20, r=.125, off=.65):
    """Codex round-2 family: sweep sign*(tau - 2t), radius 1/8, height 1, bottom cap centre (0, -sign*off*t*S*r, 0),
    bottom pieces given as (start, end) parameter angles (multiplied by sign)."""
    S = math.tau-2*t
    domain = _rectangle(0., sign*S, r, 1.)
    _, up, top, down = domain.boundaries[0]
    centre = (0., -sign*off*t*S*r, 0.)
    bottom = [ArrangementPath(EllipticArc(centre, (r, 0., 0.), (0., r, 0.), sign*a, sign*(b-a))) for a, b in pieces]
    return MaterialDomain(15, domain.support, ((*bottom, up, top, down),))


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("split", [False, True])
def test_a_split_cap_with_a_piece_on_two_chart_copies_refuses_phantom_gap(sign, split):
    """Codex C-cap round 2, finding 1: pieces (.70tW -> .80tW), (0 -> 4.5), (4.5 + .75tW -> W); the (0 -> 4.5) piece
    starts below the chart start (lifted on the high copy). Splitting it at 3.0 made delta anchoring add a 0.493t
    phantom gap (True -> False). Decision 24: a cap side of several pieces with any copy-anchored piece refuses."""
    t = 2.**-20
    W = math.tau-2*t
    middle = [(0., 3.), (3., 4.5)] if split else [(0., 4.5)]
    pieces = [(.70*t*W, .80*t*W), *middle, (4.5+.75*t*W, W)]
    with _copy_split():
        _rectangular_cylinder(_nearly_full_partial(sign, pieces), t)


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("split", [False, True])
def test_a_split_cap_with_a_piece_on_two_chart_copies_refuses_hidden_repeat(sign, split):
    """Codex C-cap round 2, finding 2 (pre-existing vs f075941): out-and-back 1.05tW -> 1.64tW -> 1.05tW, then the long
    arc (1.5t -> W) split at 3.0: the anchored start hid a 1.18t repeat (False -> True). Decision 24: refusal."""
    t = 2.**-20
    W = math.tau-2*t
    a, z = 1.05*t*W, 1.64*t*W
    tail = [(1.5*t, 3.), (3., W)] if split else [(1.5*t, W)]
    with _copy_split():
        _rectangular_cylinder(_nearly_full_partial(sign, [(a, z), (z, a), *tail]), t)


@pytest.mark.parametrize("sign", [1., -1.])
def test_a_single_arc_cap_on_two_chart_copies_keeps_its_verdict(sign):
    """Decision 24 leaves single-arc caps unchanged (delta anchoring, per-end checks)."""
    t = 2.**-20
    assert _rectangular_cylinder(_nearly_full_partial(sign, [(0., math.tau-2*t)]), t) is True


# --- Owner decision 22 (2026-12-09): the combined exact distance to the side decides, not per-component errors.

def _with_bottom(domain, bottom):
    _, up, top, down = domain.boundaries[0]
    return MaterialDomain(domain.face_id, domain.support, ((ArrangementPath(bottom), up, top, down),))


def test_a_tilted_cap_whose_midpoint_leaves_the_side_is_not_a_rectangle():
    """Codex (pre-existing): R 64, sweep pi, bottom basis (64, 0, 0), (0, 64, 32t): both ends on the bottom circle,
    the midpoint 32t above it. The tilt check (sine <= t) and the chart end check passed it: True. Expected False."""
    t = 2.**-20
    domain = _rectangle(0., math.pi, 64., 1.)
    assert _rectangular_cylinder(domain, t) is True
    tilted = EllipticArc((0., 0., 0.), (64., 0., 0.), (0., 64., 32*t), 0., math.pi)
    assert _rectangular_cylinder(_with_bottom(domain, tilted), t) is False


def test_radius_and_centre_errors_within_the_tolerance_each_add_up():
    """Codex (pre-existing): radius 64 + .75t and centre .75t off the axis: each within t, but the arc's start is
    1.5t from the bottom circle. Expected False (was True)."""
    t = 2.**-20
    domain = _rectangle(0., math.pi, 64., 1.)
    r = 64.+.75*t
    arc = EllipticArc((.75*t, 0., 0.), (r, 0., 0.), (0., r, 0.), 0., math.pi)
    assert _rectangular_cylinder(_with_bottom(domain, arc), t) is False


@pytest.mark.parametrize("height", [3., 1/3])
def test_a_cap_off_its_side_is_measured_in_length_not_in_chart_units(height):
    """A bottom cap lying 2t above z = 0: chart v = 2t / height. With height 3 the chart band (t chart units = 3t in
    length) accepted it; in length it is 2t from the side: False. With height 1/3 it was already False."""
    t = 2.**-20
    domain = _rectangle(0., math.pi, 2., height)
    arc = EllipticArc((0., 0., 2*t), (2., 0., 0.), (0., 2., 0.), 0., math.pi)
    assert _rectangular_cylinder(_with_bottom(domain, arc), t) is False


def test_a_ruling_within_the_tolerance_of_its_side_line_is_a_rectangle_side():
    """A ruling whose ends are .6t off the side line on opposite sides: every point is within .6t of the line, but
    the old direction check (1.2t across the axis) rejected it: False -> True (a correction, decision 22)."""
    t = 2.**-20
    domain = _rectangle(0., 1., 2., 1.)
    bottom, up, top, down = domain.boundaries[0]
    x, y, _ = up.curve.start
    nx, ny = -math.sin(1.), math.cos(1.)       # circumferential direction at the u = 1 side
    tilted = LinePath((x+.6*t*nx, y+.6*t*ny, 0.), (x-.6*t*nx, y-.6*t*ny, 1.))
    loop = (bottom, ArrangementPath(tilted), top, down)
    assert _rectangular_cylinder(MaterialDomain(7, domain.support, (loop,)), t) is True


def test_a_full_turn_ruling_between_seam_lines_apart_in_length_still_refuses():
    """Decision C under decision 22: radius 2, tolerance 1e-17; the seam lines at angles 0 and tau (binary64) are
    4.9e-16 apart. A ruling from the tau line to the 0 line has each end on one line only: a typed refusal (not
    False, which would depend on how the boundary is split)."""
    def at(z, angle):
        return 2.*math.cos(angle), 2.*math.sin(angle), z

    domain = _full_turn([(at(0., math.tau), at(10., 0.))], [(at(10., 0.), at(0., 0.))])
    with pytest.raises(TrimMembershipRefusal, match="not decided on a rectangle side"):
        _rectangular_cylinder(domain, 1e-17)


@pytest.mark.parametrize("sweep", [1., -1.])
@pytest.mark.parametrize("pieces", [2, 16])
def test_a_ruling_bent_off_the_support_is_not_a_rectangle_however_it_is_split(sweep, pieces):
    """Codex review of decision 24, finding 1 (pre-existing, high): radius 1, height 1, the u = 0 ruling replaced by
    (1 + 8t min(z, 1 - z), 0, z): its midpoint is 4t off the support. The direction check bounded each piece's
    displacement, so 16 pieces passed (True). Decision 22: the ends' distance to the side line decides: False."""
    t = 2.**-20
    domain = _rectangle(0., sweep, 1., 1.)
    bottom, up, top, _ = domain.boundaries[0]
    heights = [k/pieces for k in range(pieces, -1, -1)]
    points = [(1+8*t*min(z, 1-z), 0., z) for z in heights]
    down = [ArrangementPath(LinePath(a, b)) for a, b in zip(points, points[1:])]
    assert _rectangular_cylinder(MaterialDomain(7, domain.support, ((bottom, up, top, *down),)), t) is False


# --- Codex review of decision 24, finding 2 (pre-existing): a single arc's delta anchoring moves its anchored end by
# the arc's azimuth error; near the side-end threshold that flipped the verdict. The end checks must agree for the
# delta anchoring and for the arc's own azimuth (period shift), else a typed refusal.

@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("centre, start, expected", [
    (.5, -7.629400747054479e-06, True),        # own start .999997 t before the chart start, anchored .999995 t
    (.5, -7.629424398267749e-06, None),        # own 1.0000001 t (beyond), anchored .9999976 t: was True
    (.5, -7.62944652359629e-06, False),        # own 1.000003 t, anchored 1.0000005 t
    (-.5, -7.629342539568188e-06, True),       # own .999997 t, anchored .9999995 t
    (-.5, -7.629364664727929e-06, None),       # own .9999999 t (within), anchored 1.0000024 t: was False
    (-.5, -7.6293661906010145e-06, False),     # own 1.0000001 t, anchored 1.0000026 t
])
def test_a_copy_anchored_arc_end_is_checked_with_its_own_azimuth(sign, centre, start, expected):
    t = 2.**-20
    W = math.tau-10*t
    r = 1/8
    domain = _rectangle(0., sign*W, r, 1.)
    end = W*(1-.5*t)
    arc = EllipticArc((centre*t, 0., 0.), (r, 0., 0.), (0., r, 0.), sign*start, sign*(end-start))
    domain = _with_bottom(domain, arc)
    if expected is None:
        with pytest.raises(TrimMembershipRefusal, match="coverage start is not decided"):
            _rectangular_cylinder(domain, t)
    else:
        assert _rectangular_cylinder(domain, t) is expected


# --- Codex review of decision 22, round 1 (2026-12-09).

@pytest.mark.parametrize("sweep", [1., -1.])
def test_a_negative_height_rectangle_is_a_rectangle(sweep):
    """Cylinder allows a negative height; the side lengths are |height| (was False)."""
    assert _rectangular_cylinder(_rectangle(0., sweep, 1., -1.), 1e-9) is True


def _caps_and_rulings(support, bottom, top, left, right, height):
    def at(angle, z):
        return support.radius*math.cos(angle), support.radius*math.sin(angle), z

    loop = (ArrangementPath(bottom), ArrangementPath(LinePath(at(right, 0.), at(right, height))), ArrangementPath(top),
            ArrangementPath(LinePath(at(left, height), at(left, 0.))))
    return MaterialDomain(9, support, (loop,))


def test_a_cap_near_both_sides_is_not_assigned_before_the_other_side_is_decided():
    """R 1, t 1e-6, height .8t, angles -.5 .. .5; the top cap rises .7t (cos theta - cos .5) above the height and
    stays within .086t of the top circle; it is also within t of the bottom. Assigned to the bottom because the top
    was undecided, the loop was False. Codex round 2: a side no longer than twice the tolerance (here the rulings,
    .8t) is a typed refusal."""
    t = 1e-6
    h = .8*t
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., h, -.5, 1.)
    bottom = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), -.5, 1.)
    top = EllipticArc((0., 0., h-.7*t*math.cos(.5)), (1., 0., .7*t), (0., 1., 0.), -.5, 1.).subcurve(1., 0.)
    with pytest.raises(TrimMembershipRefusal, match="not longer than twice the tolerance"):
        _rectangular_cylinder(_caps_and_rulings(support, bottom, top, -.5, .5, h), t)


@pytest.mark.parametrize("start", [0., math.pi, -math.pi])
@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("height", [1., .5e-6])
def test_rulings_near_both_side_lines_across_the_chart_cut(start, sign, height):
    """R 1, t 1e-6, sweep W = tau - .1t: the two side lines are .1t apart. Caps from -.075t to W (past the chart
    start), rulings at those ends: each error is .075t. The chart coordinate put both rulings on one side (False);
    with height .5t the empty side crashed (ValueError). Every assignment is judged: True; height .5t is a side
    shorter than twice the tolerance: typed refusal (Codex round 2)."""
    t = 1e-6
    W = math.tau-.1*t
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., height, start, sign*W)
    a, b = start-sign*.075*t, start+sign*W
    u, v = (1., 0., 0.), (0., 1., 0.)
    bottom = EllipticArc((0., 0., 0.), u, v, a, b-a)
    top = EllipticArc((0., 0., height), u, v, a, b-a).subcurve(1., 0.)
    domain = _caps_and_rulings(support, bottom, top, a, b, height)
    if height < 2*t:
        with pytest.raises(TrimMembershipRefusal, match="not longer than twice the tolerance"):
            _rectangular_cylinder(domain, t)
    else:
        assert _rectangular_cylinder(domain, t) is True


@pytest.mark.parametrize("split", [False, True])
def test_an_elliptic_cap_is_decided_on_its_own_range_whatever_the_split(split):
    """R 1, t 1e-6, bottom basis lengths 1 + 1.001t and 1 over -.5 .. .5: the midpoint is 1.001t off the circle.
    Split at -.125 every sampled station was within t (refusal instead of False)."""
    t = 1e-6
    domain = _rectangle(-.5, 1., 1., 1.)
    _, up, top, down = domain.boundaries[0]
    cuts = (-.5, -.125, .5) if split else (-.5, .5)
    bottom = [ArrangementPath(EllipticArc((0., 0., 0.), (1+1.001*t, 0., 0.), (0., 1., 0.), p, q-p))
              for p, q in zip(cuts, cuts[1:])]
    assert _rectangular_cylinder(MaterialDomain(7, domain.support, ((*bottom, up, top, down),)), t) is False


def test_an_elliptic_cap_within_the_tolerance_on_its_range_is_a_side():
    """The same ellipse on .375 .. .625 stays within .867t of the circle: True (the whole-circle bound refused)."""
    t = 1e-6
    domain = _rectangle(.375, .25, 1., 1.)
    arc = EllipticArc((0., 0., 0.), (1+1.001*t, 0., 0.), (0., 1., 0.), .375, .25)
    assert _rectangular_cylinder(_with_bottom(domain, arc), t) is True


# --- Codex review of decision 22, round 2 (2026-12-09).

@pytest.mark.parametrize("sign", [1., -1.])
def test_a_full_turn_with_one_seam_ruling_on_a_short_side_refuses(sign):
    """R 1, t 1e-6, height .5t: bottom cap 0 -> (1 - .1t) sweep, one ruling, the top cap z = H (1 - cos theta)
    back to 0; the caps meet at 0 with no second ruling. Coverage passed it (True): the side is shorter than t."""
    t, h = 1e-6, .5e-6
    sweep = sign*math.tau
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., h, 0., sweep)
    a = (1-.1*t)*sweep
    bottom = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., a)
    top = EllipticArc((0., 0., h), (1., 0., -h), (0., 1., 0.), 0., a).subcurve(1., 0.)
    loop = (ArrangementPath(bottom), ArrangementPath(LinePath((math.cos(a), math.sin(a), 0.), (math.cos(a), math.sin(a), h))),
            ArrangementPath(top))
    with pytest.raises(TrimMembershipRefusal, match="not longer than twice the tolerance"):
        _rectangular_cylinder(MaterialDomain(9, support, (loop,)), t)


def test_rulings_crossing_in_a_chart_narrower_than_twice_the_tolerance_refuse():
    """R = H = 1, t 1e-6, sweep .75t: bottom over [0, W], top over [.1t, W + .1t], both increasing, rulings joining
    opposite ends (crossing in the chart): True before; a side shorter than twice the tolerance refuses."""
    t = 1e-6
    W = .75*t
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., W)
    u, v = (1., 0., 0.), (0., 1., 0.)
    at = lambda angle, z: (math.cos(angle), math.sin(angle), z)
    loop = (ArrangementPath(EllipticArc((0., 0., 0.), u, v, 0., W)), ArrangementPath(LinePath(at(W, 0.), at(.1*t, 1.))),
            ArrangementPath(EllipticArc((0., 0., 1.), u, v, .1*t, W)),
            ArrangementPath(LinePath(at(W+.1*t, 1.), at(0., 0.))))
    with pytest.raises(TrimMembershipRefusal, match="not longer than twice the tolerance"):
        _rectangular_cylinder(MaterialDomain(9, support, (loop,)), t)


@pytest.mark.parametrize("sign", [1., -1.])
def test_full_turn_caps_in_the_same_angular_direction_are_not_a_rectangle(sign):
    """Pre-existing (Codex round 2): both full-turn caps traversed in the same angular direction (winding 2) passed
    the coverage rules: True. A typed refusal now (one orientation required)."""
    domain = _rectangle(0., sign*math.tau, 1., 1.)
    bottom, up, top, down = domain.boundaries[0]
    loop = (bottom, up, ArrangementPath(top.curve.subcurve(1., 0.)), down)
    with pytest.raises(TrimMembershipRefusal, match="one orientation"):
        _rectangular_cylinder(MaterialDomain(7, domain.support, (loop,)), 1e-9)


def test_an_undecided_non_circular_cap_piece_refuses():
    """R = H = 1, t 1e-6, sweep tau - .05t: the bottom starts with a tiny ellipse (centre (1, 0, 0), basis (-.08t, 0,
    0), (0, -.16t, 0), from pi/2 + .15 sweeping -(pi + .3)) within .18t of the cap circle, then a centred arc to the
    chart end. The tiny piece fails the near-circularity premise of the copy test, whose parameter sweep made it
    cover the whole chart: False from a phantom overlap. Typed refusal."""
    t = 1e-6
    W = math.tau-.05*t
    domain = _rectangle(0., W, 1., 1.)
    _, up, top, down = domain.boundaries[0]
    e0, sweep = math.pi/2+.15, -(math.pi+.3)
    tiny = EllipticArc((1., 0., 0.), (-.08*t, 0., 0.), (0., -.16*t, 0.), e0, sweep)
    x, y, _ = (float(c) for c in tiny.evaluate(1.))
    rest = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), math.atan2(y, x), W-math.atan2(y, x))
    sx, sy, _ = (float(c) for c in tiny.evaluate(0.))
    start_ruling = ArrangementPath(LinePath((sx, sy, 1.), (sx, sy, 0.)))
    loop = (ArrangementPath(tiny), ArrangementPath(rest), up, top, start_ruling)
    with pytest.raises(TrimMembershipRefusal, match="not circular enough"):
        _rectangular_cylinder(MaterialDomain(7, domain.support, (loop,)), t)


def test_the_cap_bisection_visits_both_halves_before_its_budget():
    """v = 2**-23, t = 5v, R = H = 1: bottom arc over [-1, 1] with planar radius 1 + 3v and height v (4 - sin theta),
    rulings to its actual ends. Every point at negative theta is beyond t (the left end 1.139t); at theta 0 the
    distance is exactly t. Depth first spent the budget next to 0: refusal instead of False."""
    v = 2.**-23
    t = 5*v
    domain = _rectangle(-1., 2., 1., 1.)
    _, _, top, _ = domain.boundaries[0]
    r = 1+3*v
    arc = EllipticArc((0., 0., 4*v), (r, 0., 0.), (0., r, -v), -1., 2.)
    at = lambda angle, z: (math.cos(angle), math.sin(angle), z)
    first, last = (tuple(float(c) for c in arc.evaluate(q)) for q in (0., 1.))
    loop = (ArrangementPath(arc), ArrangementPath(LinePath(last, at(1., 1.))), top,
            ArrangementPath(LinePath(at(-1., 1.), first)))
    assert _rectangular_cylinder(MaterialDomain(7, domain.support, (loop,)), t) is False


def test_a_non_finite_start_angle_is_a_typed_refusal():
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., float("nan"), 1.)
    loop = (ArrangementPath(LinePath((1., 0., 0.), (1., 0., 1.))),)
    with pytest.raises(TrimMembershipRefusal):
        _rectangular_cylinder(MaterialDomain(7, support, (loop,)), 1e-6)


@pytest.mark.parametrize("sign", [1., -1.])
def test_a_straight_chord_within_the_tolerance_of_a_cap_is_not_a_cap(sign):
    """Codex review of decision 22, round 2 (contract question, decided 2026-12-09 as main): R = H = 1, tolerance
    1e-6, sweep +-.001, the four chart corners joined by straight segments. Each cap chord lies within 1.25e-7 of
    its cap circle, but a cap side is an elliptic arc: the chords are judged as rulings only, and the boundary is
    not a native rectangle (False on main and here)."""
    sweep = sign*.001
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., sweep)

    def corner(fraction, z):
        return math.cos(fraction*sweep), math.sin(fraction*sweep), z
    loop = (ArrangementPath(LinePath(corner(0, 0.), corner(1, 0.))),
            ArrangementPath(LinePath(corner(1, 0.), corner(1, 1.))),
            ArrangementPath(LinePath(corner(1, 1.), corner(0, 1.))),
            ArrangementPath(LinePath(corner(0, 1.), corner(0, 0.))))
    assert _rectangular_cylinder(MaterialDomain(7, support, (loop,)), 1e-6) is False
