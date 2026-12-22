"""Owner decision 207 (3): where main's branch stations do not correspond to the exact contacts, the exact contacts
are published, each proved on the supports; whatever is not proved stays the typed refusal."""
from fractions import Fraction
import math

import numpy as np
import pytest

from anygeometry import r4_angular_loop, r4_legacy_member_support as support
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.branch_supports import BezierRuledSupport
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath
from anygeometry.quadric_algebra import QuadricSupport, RuledSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_legacy_member_support import R4MemberSupportRefusal, _segment_near_quadric, certify_branch_support
from anygeometry.surfaces import Cylinder


def _form(quadric):
    return support._symmetric_form(quadric.exact_relative((0., 0., 0.)))


def _q(*values):
    return tuple(Fraction(v) for v in values)


def _on_quadric(form, point, tolerance):
    return _segment_near_quadric(form, point, point, tolerance)


def test_the_distance_proof_to_a_quadric_is_a_bound_and_never_accepts_a_farther_point():
    tol = Fraction(1, 1000)
    cylinder = _form(QuadricSupport("cylinder", (0., 0., 0.), (0., 0., 1.), 1.))
    plane = _form(QuadricSupport("plane", (0., 0., 0.), (0., 0., 3.)))
    for gap, near in ((0, True), (Fraction(9, 10), True), (Fraction(11, 10), False)):
        for sign in (1, -1):
            assert _on_quadric(cylinder, _q(1+sign*gap*tol, 0, 5), tol) is near
            assert _on_quadric(plane, _q(7, 8, sign*gap*tol), tol) is near
    assert not _on_quadric(cylinder, _q(0, 0, 0), tol)                  # no gradient: nothing is proved
    assert not _on_quadric(cylinder, _q(1+Fraction(1, 2**80), 0, 0), Fraction(0))
    assert _on_quadric(cylinder, _q(1, 0, 0), Fraction(0))


def test_the_segment_proof_covers_the_points_between_the_ends():
    tol = Fraction(1, 1000)
    cylinder = _form(QuadricSupport("cylinder", (0., 0., 0.), (0., 0., 1.), 1.))
    assert _segment_near_quadric(cylinder, _q(1, 0, 0), _q(1, 0, 9), tol)
    assert not _segment_near_quadric(cylinder, _q(1, 0, 0), _q(0, 1, 0), tol)       # a chord: both ends on it
    assert not _segment_near_quadric(cylinder, _q(1, 0, 0), _q(-1, 0, 0), tol)      # through the axis
    short = Fraction(1, 20)                                                         # sagitta about 3e-4
    end = (1-short**2)/(1+short**2), 2*short/(1+short**2), Fraction(0)
    assert not _segment_near_quadric(cylinder, _q(1, 0, 0), end, tol)
    assert _segment_near_quadric(cylinder, _q(1, 0, 0), end, 2*tol)


def _line(low=0., high=1., y=0.):
    """The straight branch x(t), z = 0 of the wall y = ``y`` (rulings along z)."""
    middle = low+(high-low)/2
    first = BezierRuledSupport(((low, y, 0.), (middle, y, 0.), (high, y, 0.)), (0., 0., 1.))
    return BezierQuadricCurve(first, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 0., 1.)


def _pair(first, second):
    """(x - first)(x - second) = 0."""
    return QuadricSupport("general", matrix=(1., 0., 0., 0., 0., 0., 0., 0., 0.),
                          linear=(-(first+second)/2, 0., 0.), constant=first*second)


def test_contacts_a_rounding_apart_in_the_parameter_but_not_in_space_are_both_published():
    # Codex r1 finding 1: stations 2**-47 apart, contacts one unit apart
    curve = _line(-2.**46, 2.**46)
    assert certify_branch_support(curve, _pair(0., 1.), 1e-9, (), lambda: None) == (.5, .5+2.**-47)
    plane = QuadricSupport("plane", (0., 0., 0.), (1., 0., 0.))
    assert certify_branch_support(curve, plane, 1e-9, (), lambda: None) == (.5,)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, plane, 1e-9, (.5+2.**-47,), lambda: None)


def test_a_wider_tolerance_never_loses_exactly_published_contacts():
    # Codex r2 finding 2: at a contact Q is zero, so the proof needs no step as long as the tolerance
    first = BezierRuledSupport(((-.5, -2.**46, 0.), (0., 0., 0.), (.5, 2.**46, 0.)), (0., 0., 1.))
    curve = BezierQuadricCurve(first, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 0., 1.)
    for tol in (1e-16, 1e-14, 1e-9, 1e-3):
        assert certify_branch_support(curve, _pair(0., 2.**-47), tol, (), lambda: None) == (.5, .5+2.**-47)


def test_a_station_of_main_off_the_support_is_not_dropped_as_a_duplicate():
    # Codex r2 finding 1: the evaluated fold end is off the second support, so nothing joins it to a contact
    b = 2.**-32
    x, y = (lambda t: 2.**20*(t-.25)), (lambda t: b*(2.**-21-4*(t-.25)))
    first = BezierRuledSupport(tuple((x(t), y(t), 0.) for t in (0., .5, 1.)), (0., 0., 1.))
    second = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(-2.**-21, 0., 0.),
                            constant=-2.**-42)
    curve = BezierQuadricCurve._make(first, second, .25, .5, 1, "left_square")
    plane = QuadricSupport("plane", (0., 0., 0.), (0., 1., b))
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        curve.roots_on(plane, tolerance=1e-10)


def test_a_contact_at_the_middle_of_a_both_sine_chart_is_published_at_one_half():
    # Codex r3 finding 1: the inverted chart position rounds to .5000000000000001, on the other fold anchor
    d = 2.**-43
    first = BezierRuledSupport(((-2+d, 0., 0.), (-2*d, 0., 0.), (2+3*d, 0., 0.)), (0., 1., 0.))
    cylinder = QuadricSupport("cylinder", (0., 0., 0.), (0., 0., 1.), 1.)
    curve = BezierQuadricCurve(first, cylinder, .25, .5, 1, "both_sine")
    assert curve.roots_on(QuadricSupport("plane", (0., 1., 0.), (0., 1., 0.)), tolerance=1e-14) == (.5,)


def test_a_regular_end_is_never_kept_for_a_root_of_the_sibling_branch():
    # Codex r3 finding 2: only a fold end stands for a ghost; the end of this linear chart is regular
    e, d = 2.**-30, 2.**-23
    h = -e*(d+.25)*(d-.5)/2
    first = BezierRuledSupport(((0., 0., 0.), (.5, 0., 0.), (1., 0., 0.)), (0., 0., 1.))
    second = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., .5, 0.), constant=-h*h)
    curve = BezierQuadricCurve(first, second, 0., 1., 1)
    other = QuadricSupport("general", matrix=(e, 0., 0., 0., 0., 0., 0., 0., 0.), linear=(-e/8, 0., -.5),
                           constant=h-e/8)
    assert not curve._is_fold_end(0)
    assert curve.roots_on(other, tolerance=e/4) == (.5,)


def test_a_published_point_is_joined_to_its_contact_within_the_band_of_every_support():
    # Codex r1 finding 2: at a fold the point main's evaluator gives can be far (against tol) from the exact contact.
    # It is published only while the whole segment between them is proved in the band of all three surfaces.
    cylinder = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    parabola = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., -.5, 0.),
                              constant=-2.**-42)
    curve = QuadricIntersectionCurve(cylinder, parabola, 0., .5, 1, "left_square")
    plane = QuadricSupport("plane", (0., 0., 0.), (0., 1., 0.))
    point, contact = _q(*curve.evaluate(0.)), _q(1, 0, Fraction(1, 2**21))
    for tol in (1e-10, 1e-13):
        joined = all(_segment_near_quadric(_form(form), point, contact, Fraction(tol))
                     for form in (parabola, plane, curve.first.quadric()))
        assert joined is (tol == 1e-10)
        if joined:
            assert certify_branch_support(curve, plane, tol, (), lambda: None) == (0.,)
        else:
            with pytest.raises(R4MemberSupportRefusal):
                certify_branch_support(curve, plane, tol, (), lambda: None)


def test_an_authored_cone_is_never_judged_by_the_rounded_support():
    # Codex r1 finding 3: the stored support is a cylinder, the authored cone is 1024 tolerances from the midpoint
    axis, height = (0., 0., 1.), 2.**1016
    level = height*(1-2.**-20)
    first = BezierRuledSupport(((-2.**-77, 0., 0.), (0., 0., 0.), (2.**-77, 0., 0.)), axis)
    curve = BezierQuadricCurve(first, QuadricSupport("plane", (0., 0., level), axis), 0., 1.)
    cylinder = QuadricSupport("cylinder", (0., 0., 0.), axis, 2.**-60)
    authored = 2.**-60, 0., height
    # at this level the authored cone's radius is 2**-80 (two contacts), the stored cylinder's 2**-60 (none)
    assert certify_branch_support(curve, cylinder, 2.**-90, (), lambda: None, authored=authored) == (.4375, .5625)
    assert certify_branch_support(curve, cylinder, 2.**-90, (), lambda: None) == ()
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, cylinder, 2.**-90, (.5,), lambda: None, authored=authored)


@pytest.mark.parametrize("cone", [False, True])
def test_the_ruled_support_is_the_stored_rulings_not_the_nominal_radius(cone):
    # every point of the exact rulings is an exact zero of the form, also where the stored directions are not unit
    first = RuledSupport((2., 2., 0.), (0., 0., 1.), (.7071067811865475, .7071067811865475, 0.), 1.4, .3 if cone else 0.)
    transform = ((0., 2., 0., 5.), (1., 0., 0., -3.), (0., 1., 3., 7.), (0., 0., 0., 1.))
    m, l, c = support._ruled_form(first, transform)
    p, d, _reach = first.exact_rows()
    for cosine, sine in ((1, 0), (0, 1), (Fraction(3, 5), Fraction(-4, 5))):
        for s in (Fraction(0), Fraction(7, 3), Fraction(-2)):
            y = [Fraction(first.origin[i])+sum(w*(p[k][i]+s*d[k][i]) for k, w in enumerate((1, cosine, sine)))
                 for i in range(3)]
            x = [sum(Fraction(row[j])*y[j] for j in range(3))+Fraction(row[3]) for row in transform[:3]]
            assert sum(x[i]*(sum(m[i][j]*x[j] for j in range(3))+2*l[i]) for i in range(3))+c == 0


def test_a_point_farther_than_the_tolerance_from_the_stored_rulings_is_refused():
    # Codex r1 (decision 213) finding 1: (3, 3, 0) is 2.51e-16 from the stored rulings, 1.25e-16 from the nominal radius
    cylinder = Cylinder((2., 2., 0.), (0., 0., 1.), (1., 1., 0.), math.nextafter(math.sqrt(2.), 0.), 4.)
    second = QuadricSupport("general", matrix=(0.,)*8+(1.,), linear=(.5, -.5, 0.), constant=-2.**-54)
    curve = QuadricIntersectionCurve(cylinder, second, 0., .5, 1, "left_square")
    target = QuadricSupport("plane", (0., 0., 0.), (-1., 1., 0.))
    assert curve.evaluate(0.).tolist() == [3., 3., 0.]
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        curve.roots_on(target, tolerance=1.8e-16)
    assert curve.roots_on(target, tolerance=1e-15) == (0.,)


def test_a_station_main_proposed_is_tried_where_the_inverted_position_is_not_proved():
    # Codex r1 (decision 213) finding 2: near the fold the evaluated curve passes the contact at another parameter
    h, d = 2.**-10, 2.**-44
    wall = BezierRuledSupport(((-.25, -2.**18, 0.), (.25, 2.**18, 0.), (.75, 3*2.**18, 0.)), (0., 0., 1.))
    second = QuadricSupport("general", matrix=(0.,)*8+(1.,), linear=(-1., 0., 0.), constant=-2*d)
    curve = BezierQuadricCurve._make(wall, second, .25, .5, 1, "left_square")
    plane = QuadricSupport("plane", (0., 0., h), (0., 0., 1.))
    assert curve._legacy_roots_on(plane, tolerance=2.**-42) == (h,)
    assert curve.roots_on(plane, tolerance=2.**-42) == (h,)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, plane, 2.**-42, (), lambda: None)


def test_a_chart_end_is_tried_for_a_contact_in_the_chart_next_to_it():
    # Codex r2 (decision 213) finding 1: the fold contact lies in the chart, and only the end's point is proved for it
    h, d = 2.**-46, 2.**-95
    wall = BezierRuledSupport(((0., 0., 0.), (.5, 0., 0.), (1., 0., 0.)), (0., 0., 1.))
    second = QuadricSupport("general", matrix=(0.,)*8+(1.,), linear=(-.5, 0., 0.), constant=d)
    curve = BezierQuadricCurve._make(wall, second, 0., 1., 1, "left_square")
    other = QuadricSupport("general", matrix=(0.,)*8+(1.,), linear=(0., 0., -h/2), constant=0.)
    proposed, = curve._legacy_roots_on(other, tolerance=h/32)           # the evaluated curve meets z = h there
    assert proposed == pytest.approx(h, rel=1e-9, abs=0.)
    assert curve.roots_on(other, tolerance=h/32) == (0., proposed)


def test_the_distance_to_a_sheared_wall_is_measured_in_the_world():
    # Codex r2 (decision 213) finding 2: a shear along the ruling, both evaluated points exactly on their contacts
    a, b = .5, .5+2.**-46
    wall = BezierRuledSupport(((0., 0., 0.), (1.5, 0., 0.), (3., 0., 0.)), (0., 0., 1.))
    curve = BezierQuadricCurve(wall, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 0., 1.).transformed(
        ((1., 0., 0., 0.), (0., 1., 0., 0.), (32., 0., 1., 0.), (0., 0., 0., 1.)))
    stations = curve.roots_on(_pair(a, b), tolerance=5e-17)
    assert [curve.evaluate(station)[0] for station in stations] == [a, b]


def test_an_end_of_main_is_kept_only_for_a_contact_beyond_it():
    # Codex r1 finding 4: main's matcher lets an end stand for a contact beyond it, and so does the exact list
    curve = _line()
    beyond = _pair(-2.**-29, .5)
    assert certify_branch_support(curve, beyond, 1e-8, (), lambda: None) == (.5,)
    assert certify_branch_support(curve, beyond, 1e-8, (0.,), lambda: None) == (0., .5)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, beyond, 1e-9, (0.,), lambda: None)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, beyond, 1e-8, (0., 1.), lambda: None)


def test_an_end_of_main_at_a_fold_is_kept_for_the_siblings_contact_there_and_only_there():
    # z^2 = y + d on the unit cylinder: the plane z = -h meets only the sibling (z < 0) half, h from this branch's fold
    cylinder = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    parabola = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., -.5, 0.),
                              constant=-2.**-42)
    curve = QuadricIntersectionCurve(cylinder, parabola, 0., .5, 1, "left_square")
    plane = QuadricSupport("plane", (0., 0., -2.**-21), (0., 0., 1.))
    height = abs(curve.evaluate(0.)[2]+2.**-21)
    wide, narrow = 1.5*height, height/2
    assert certify_branch_support(curve, plane, wide, (), lambda: None) == ()
    assert certify_branch_support(curve, plane, wide, (0.,), lambda: None) == (0.,)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, plane, height/100, (0.,), lambda: None)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(curve, plane, narrow, (0., 1.), lambda: None)


def test_chart_positions_and_stations_invert_each_other():
    first = BezierRuledSupport(((0., 0., 0.), (1., 2., 0.), (3., 0., 0.)), (0., 0., 1.))
    plane = QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.))
    for mode in ("linear", "left_square", "right_square", "both_sine"):
        curve = BezierQuadricCurve._make(first, plane, 0., 1., 1, mode)
        for position in (0, Fraction(1, 2**60), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), 1-Fraction(1, 2**40), 1):
            station = support._chart_station(curve, Fraction(position))
            assert 0. <= station <= 1.
            assert abs(support._chart_position(curve, station)-position) <= Fraction(1, 2**50)
            assert float(curve._chart(np.array([station]))[0][0]) == pytest.approx(float(position), abs=1e-15)


def _circle(start=-.5):
    cylinder = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    level = QuadricSupport("general", matrix=(0., 0., 0., 0., 0., 0., 0., 0., 1.), linear=(0., 0., 0.), constant=-1.)
    return QuadricIntersectionCurve(cylinder, level, start, 1., 1)


def test_a_station_of_main_with_no_contact_nearby_stays_a_refusal():
    # the exact contact is published, but main's second station is not in its tolerance contact: never dropped
    plane = QuadricSupport("plane", (1., 0., 1.), (0., 1., 0.))
    assert certify_branch_support(_circle(), plane, 1e-9, (), lambda: None) == (.5,)
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        certify_branch_support(_circle(), plane, 1e-9, (.5, .8), lambda: None)


def test_a_contact_whose_point_is_not_proved_on_the_supports_stays_a_refusal():
    # coordinates near 1e30: the rounded point is 1e14 from the plane, so no station may be published
    first = BezierRuledSupport(((1e30, 5e29, 0.), (2.3e30, 1.5e30, 0.), (1.3e29, 2.2e30, 0.)), (0., 0., 1.))
    curve = BezierQuadricCurve(first, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 0., 1.)
    plane = QuadricSupport("plane", (0., 0., 0.), (-.9, .6, .1))
    assert curve._legacy_roots_on(plane, tolerance=1e-9) == ()
    with pytest.raises(R4MemberSupportRefusal, match="correspond"):
        curve.roots_on(plane, tolerance=1e-9)


def _outcome(curve, other, published=(), tol=1e-8):
    try:
        return certify_branch_support(curve, other, tol, published, lambda: None)
    except R4MemberSupportRefusal:
        return "refused"


@pytest.fixture
def sides(monkeypatch):
    """Records what the exact side decision returns, so a case that never reaches it cannot pass for one that does."""
    seen, original = [], support._exact_branch_stations

    def spy(*args):
        *rest, side = args

        def recorded(root):
            seen.append(side(root))
            return seen[-1]
        return original(*rest, recorded)
    monkeypatch.setattr(support, "_exact_branch_stations", spy)
    return seen


@pytest.mark.parametrize("beyond", [5e-12, 5e-13, 2.**-60, 2.**-150])
def test_a_contact_outside_the_chart_never_makes_a_station_and_only_keeps_an_end_main_proposed(beyond):
    # Codex r4 finding 2 and decision 213 (3): however near the end, inside main's seeding window or not
    curve = _line()
    for other, end in ((_pair(-beyond, .5), 0.), (_pair(.5, 1.+max(beyond, 2.**-52)), 1.)):
        assert _outcome(curve, other) == (.5,)
        assert _outcome(curve, other, (end,)) == tuple(sorted((.5, end)))


def test_a_root_box_reaching_into_the_window_from_outside_makes_no_station():
    # Codex r4 finding 2 itself: the contact lies below u = 0, outside main's window; its enclosure ends at zero
    size, a = 2.**30, .25
    b = a+2.**-49
    wall = BezierRuledSupport(((0., 0., 0.), (size/2, 0., 0.), (size, 1., 0.)), (0., 0., 1.))       # (size u, u^2)
    curve = BezierQuadricCurve._make(wall, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 1e-12, .5, 1, "linear")
    h = .5/size
    other = QuadricSupport("general", matrix=(0., h, 0., h, 0., 0., 0., 0., 0.),
                           linear=(a*b/size/2, -(a+b)/2, 0.), constant=2.**-124)
    stations = curve.roots_on(other, tolerance=1e-8)
    assert len(stations) == 1 and stations[0] == pytest.approx(.499999999998, abs=1e-13)


@pytest.mark.parametrize("start, sweep", [(0., 1.), (1., -1.), (.25, .5), (.75, -.5)])
@pytest.mark.parametrize("end", [0, 1])
def test_the_side_of_a_contact_whose_box_straddles_a_chart_end_is_exact(start, sweep, end, sides):
    t = start+end*sweep                                                 # exact for these values
    wall = BezierRuledSupport(((-t, 0., 0.), (.5-t, 0., 0.), (1.-t, 0., 0.)), (0., 0., 1.))         # x = u - t
    curve = BezierQuadricCurve._make(wall, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), start, sweep, 1, "linear")
    inward = sweep if end == 0 else -sweep
    reached = 0
    for k in (112, 115, 150, 300, 500):
        for sign in (1, -1):
            plane = QuadricSupport("plane", (sign*2.**-k, 0., 0.), (1., 0., 0.))
            # x^2 + b x - sign 2^-k: an irrational root near sign 2^-k / b; the other root is outside the chart
            irrational = QuadricSupport("general", matrix=(1.,)+(0.,)*8, linear=(math.copysign(.25, inward), 0., 0.),
                                        constant=-sign*2.**-k)
            for other, inside in ((plane, sign*inward > 0), (irrational, sign > 0)):
                sides.clear()
                stations = _outcome(curve, other)
                assert len(stations) == int(inside)                     # a contact proved inside has its own float
                assert all(abs(station-end) < 1e-30 for station in stations)
                assert set(sides) <= {0 if inside else (1 if end else -1)}
                reached += bool(sides)
                assert len(_outcome(curve, other, (float(end),))) == 1
        # two irrational contacts, one on each side, closer than the root isolation: refused before the decision
        assert _outcome(curve, QuadricSupport("general", matrix=(1.,)+(0.,)*8, linear=(0.,)*3,
                                              constant=-2.**(1-2*k))) == "refused"
    assert reached >= 8                                                 # of 20: the decision really is exercised


@pytest.mark.parametrize("sweep", [1., -1.])
def test_an_angular_contact_is_decided_at_angle_zero_only_and_otherwise_refuses(sweep, sides):
    cylinder = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    level = QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.))
    zero = QuadricIntersectionCurve(cylinder, level, 0., sweep, 1)
    for published in ((), (0.,)):
        assert _outcome(zero, QuadricSupport("plane", (0., 0., 0.), (0., 1., 0.)), published, 1e-9) == (0.,)
    assert set(sides) <= {0}
    # the contact at atan(a) lies within its box of the start angle a: neither side is proved
    a = 2.**-100
    near = QuadricIntersectionCurve(cylinder, level, a, sweep, 1)
    sides.clear()
    assert _outcome(near, QuadricSupport("plane", (0., 0., 0.), (-a, 1., 0.)), (), 1e-9) == "refused"
    assert sides == [None]


@pytest.mark.parametrize("sweep", [2.**-30, -2.**-30])
@pytest.mark.parametrize("published", [(), (0.,), (1.,), (0., 1.)])
def test_an_angular_box_over_both_ends_gives_no_untyped_result(sweep, published, sides):
    cylinder = Cylinder((0., 0., -2.), (0., 0., 1.), (1., 0., 0.), 1., 4.)
    curve = QuadricIntersectionCurve(cylinder, QuadricSupport("plane", (0., 0., 0.), (0., 0., 1.)), 2.**70, sweep, 1)
    u = 2.**70
    plane = QuadricSupport("plane", (0., 0., 0.), (-math.sin(u), math.cos(u), 0.))
    assert _outcome(curve, plane, published, 1e-9) == "refused"


@pytest.mark.parametrize("tolerance", [1.5*2**-46, 1e-9])
def test_a_loop_query_that_is_answered_without_the_exact_stations_is_unchanged(tolerance):
    # Codex r4 finding 1: the loop walk is main's, so no tolerance below the fold gap refuses an answered query
    chart_support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., math.pi)
    frame = tuple(tuple(Fraction(int(i == j)) for i in range(3)) for j in range(3))
    chart = r4_angular_loop.StoredChart(1, chart_support, (Fraction(0),)*3, frame)
    delta = 2.**-46
    first = BezierRuledSupport(((-2+delta, 0., -1.5), (delta, 0., 2.5), (2+delta, 0., -1.5)), (0., 1., 0.))
    arch = BezierQuadricCurve(first, QuadricSupport.from_surface(chart_support), .25, .5, 1, "both_sine")
    base = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi)
    loop = r4_angular_loop.AngularLoop.bind(chart, (ArrangementPath(arch), ArrangementPath(base)))
    assert loop.classify((3, 0), tolerance) == "Exterior"
