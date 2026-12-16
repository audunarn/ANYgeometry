"""Partial material loops with CylinderIntersectionCurve spans (docs/PARTIAL_LOOP_CERTIFICATION.md).

The fixtures are the ANYmesher assemblies (rounded slots, saddle, pierced tube, branch window), rebuilt from
public ANYgeometry API so the geometry suite does not depend on ANYmesher."""
from math import asin, cos, pi, sin, sqrt

from collections import Counter

from fractions import Fraction

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, OrientedEdge, plan_intersections, trim_face
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc

CENTER = pi/8


def _oblique_shell(*, saddle=False):
    m = GeometryModel()
    pitch = pi/4
    angles = [i*pitch for i in range(8)]
    low = m.add_points([(cos(a), sin(a), .25*sin(a)) for a in angles])
    high = m.add_points([(cos(a), sin(a), 2+(2.25-sin(a)**2)**.5 if saddle else 3+.5*cos(a)) for a in angles])
    lines = [m.add_line(b, a) if i % 2 else m.add_line(a, b) for i, (a, b) in enumerate(zip(low, high))]
    faces = []
    for i, a in enumerate(angles):
        j = (i+1) % 8
        bottom = m.add_curve(low[i], low[j], EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., .25), a, pitch))
        surface = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 5., a, pitch)
        if saddle:
            other = Cylinder((-2., 0., 2.), (1., 0., 0.), (0., 1., 0.), 1.5, 4., 0., pi)
            cut = CylinderIntersectionCurve(surface, other, a, pitch, 1)
        else:
            cut = EllipticArc((0., 0., 3.), (1., 0., .5), (0., 1., 0.), a, pitch)
        top = m.add_curve(high[i], high[j], cut)
        loop = (OrientedEdge(bottom, True), OrientedEdge(lines[j], j % 2 == 0),
                OrientedEdge(top, False), OrientedEdge(lines[i], i % 2 == 1))
        start = i % 4
        faces.append(m.add_face_from_loop(loop[start:]+loop[:start], surface=surface))
    m.add_sheet(tuple(faces))
    return m, lines


def _flipped(loop):
    return tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop))


def _slots(specs, *, flip=False):
    m, lines = _oblique_shell()
    face = min(m.faces)
    main = m.faces[face].surface
    loops = []
    for z, length, radius in specs:
        a, b = CENTER-asin(radius), CENTER+asin(radius)
        low, high = z-length/2, z+length/2
        p, q, r, s = m.add_points([(cos(t), sin(t), h) for t, h in ((a, low), (a, high), (b, high), (b, low))])

        def cap(height, sign):
            tool = Cylinder((0., 0., height), (cos(CENTER), sin(CENTER), 0.), (-sin(CENTER), cos(CENTER), 0.),
                            radius, 2., 0., 2*pi)
            return CylinderIntersectionCurve(main, tool, a, b-a, sign, "both_sine")

        loops.append((OrientedEdge(m.add_line(q, p), False), OrientedEdge(m.add_curve(q, r, cap(high, 1)), True),
                      OrientedEdge(m.add_line(r, s), True), OrientedEdge(m.add_curve(p, s, cap(low, -1)), False)))
    trim_face(m, face, tuple(map(_flipped, loops)) if flip else tuple(loops))
    return m


LONG = [(1.6, 1., .155)]
PAIR = [(1.25, .3, .14), (1.95, .3, .14)]


def _pierced(*, flip=False):
    m, _ = _oblique_shell()
    face = min(m.faces)
    main = m.faces[face].surface
    z, radius = 1.6, .22
    a, b = CENTER-asin(radius), CENTER+asin(radius)
    axis = (cos(CENTER), sin(CENTER), 0.)
    cross = Cylinder((0., 0., z), axis, (-sin(CENTER), cos(CENTER), 0.), radius, 2., 0., 2*pi)
    p = m.add_points([(cos(t), sin(t), z+h) for t, h in ((a, 0.), (CENTER, radius), (b, 0.), (CENTER, -radius))])
    angles = [a, CENTER, b, CENTER, a]
    edges = [m.add_curve(p[i], p[(i+1) % 4], CylinderIntersectionCurve(
        main, cross, angles[i], angles[i+1]-angles[i], 1 if i < 2 else -1, "right_square" if i % 2 else "left_square"))
        for i in range(4)]
    loop = tuple(OrientedEdge(e, True) for e in edges)
    trim_face(m, face, (_flipped(loop) if flip else loop,))
    return m


def _branch_window():
    m, _ = _oblique_shell()
    face = min(m.faces)
    support = m.faces[face].surface
    tool = Cylinder((-2., 0., 1.6), (1., 0., 0.), (0., 1., 0.), .85, 4., 0., 2*pi)
    a, b = .18, .59
    p, q, r, s = m.add_points([(cos(t), sin(t), 1.6+sign*sqrt(.85**2-sin(t)**2))
                               for t, sign in ((a, -1), (a, 1), (b, 1), (b, -1))])
    edges = (m.add_line(p, q), m.add_curve(q, r, CylinderIntersectionCurve(support, tool, a, b-a, 1)),
             m.add_line(r, s), m.add_curve(s, p, CylinderIntersectionCurve(support, tool, b, a-b, -1)))
    trim_face(m, face, (tuple(OrientedEdge(e, True) for e in edges),))
    return m


def _query(model, z, angle=CENTER):
    return model.project_to_face_many(min(model.faces), [(cos(angle), sin(angle), z)])


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("specs,heights", [(LONG, (.6, 2.4)), (PAIR, (.6, 1.6, 2.4))])
def test_slot_material_membership_is_accepted_and_exact(specs, heights, flip):
    m = _slots(specs, flip=flip)
    for z in heights:
        points, uv, distance = _query(m, z)[:3]
        assert np.allclose(points[0], (cos(CENTER), sin(CENTER), z), rtol=0, atol=1e-12)
        assert np.allclose(uv[0], (.5, (z+1.)/5.), rtol=0, atol=1e-12) and distance[0] < 1e-12


# Nearest-material projections of queries inside an opening: (spec, z) -> (distance, height of the projection),
# measured on the accepted route and checked against the geometry (round caps: straight part plus the radius).
OPENING = {("long", 1.0): (.055, .945), ("long", 1.6): (.15547, 1.6), ("pair", 1.25): (.14035, 1.25),
           ("pair", 1.8): (.14, 1.66)}


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("name,specs", [("long", LONG), ("pair", PAIR)])
def test_slot_interior_projects_to_the_opening_boundary(name, specs, flip):
    """A query inside an opening projects to the opening's own boundary at the expected distance, never to itself."""
    m = _slots(specs, flip=flip)
    for (spec, z), (expected, height) in OPENING.items():
        if spec != name:
            continue
        points, _, distance = _query(m, z)[:3]
        assert abs(distance[0]-expected) < 1e-4 and abs(points[0][2]-height) < 1e-4


@pytest.mark.parametrize("flip", [False, True])
def test_pierced_membership(flip):
    m = _pierced(flip=flip)
    for z in (1.0, 2.2):                                    # below and above the aperture
        points, _, distance = _query(m, z)[:3]
        assert np.allclose(points[0], (cos(CENTER), sin(CENTER), z), atol=1e-12) and distance[0] < 1e-12


@pytest.mark.parametrize("build", [lambda: _oblique_shell(saddle=True)[0], _pierced, _branch_window])
def test_closed_assembly_plans(build):
    m = build()
    before = {e: m.edges[e] for e in m.edges}
    plan = plan_intersections(m, tuple(m.faces), policy="connect")
    assert sorted(a.face_id for a in plan.arrangements) == sorted(m.faces)        # one arrangement per owner
    assert not (plan.contacts or plan.face_contacts or plan.interior_contacts or plan.skew_contacts)
    assert before == {e: m.edges[e] for e in m.edges}      # the model is untouched: no new or duplicated edge
    for a in plan.arrangements:                            # per owner: exactly its own authored edges, once each
        authored = Counter(use.edge for loop in (m.faces[a.face_id].loop, *m.faces[a.face_id].holes) for use in loop)
        assert Counter(path.source_edge for path in a.paths) == authored


def test_exact_anchored_branch_radial_error_is_measured():
    """A both_sine branch read on its SECOND carrier's chart leaves the chart cylinder by the stored anchor's
    residual; the span's radial error and radii must say so (cylinder_uv measures it)."""
    from fractions import Fraction

    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_angular_loop import _Span
    from anygeometry.r4_default_ordering import StoredChart

    first = Cylinder((0, 0, -2e6), (0, 0, 1), (1, 0, 0), 1., 4e6, -1., 2.)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), .51, 4., 0., 6.0)
    curve = CylinderIntersectionCurve(first, second, -.5, 1., 1, "both_sine")
    span = _Span.bind(StoredChart.bind(1, second), curve)
    engine = Canonical(1)
    t = engine.box(Fraction(1, 2)+Fraction(1, 2**54))           # no binary64 representative: exact curve only
    _, error, rho, _ = span._cylinder_box(engine, t)
    assert error > .03 and rho.lo < .51-.03 < .51 < rho.hi + 1e-9


def test_translated_first_carrier_keeps_the_fallback_answers():
    """A carrier outside the native-carrier contract keeps the old refusal that selects the G26-G28 fallbacks."""
    from test_r4_final_g26_clamp_span_callback import _domain

    first = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 3.)
    second = Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), .5, 2, -3.5, 2.2)
    domain = _domain(CylinderIntersectionCurve(first, second, .4, -.8, 1))
    assert domain.contains_uv((.5, .75), 1e-8, boundary=False) is True
    assert domain.contains_uv((.5, .25), 1e-8) is False


def test_turn_lift_unique_representative_only():
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.exact_predicates import _BudgetExhausted
    from anygeometry.r4_angular_loop import _turn_lift

    engine, center = Canonical(1), Fraction(1, 8)
    lifted = _turn_lift(engine, center, engine.add(engine.box(Fraction(-1, 10)), engine.mul(2, engine.pi())))
    assert -.11 < float(lifted.lo) and float(lifted.hi) < -.09                 # one turn back
    with pytest.raises(_BudgetExhausted):                                        # straddles the antipode
        _turn_lift(engine, center, Box(Fraction(32, 10), Fraction(335, 100)))
    assert _turn_lift(engine, center, Box(Fraction(1, 10), Fraction(2, 10))) == Box(Fraction(1, 10), Fraction(2, 10))


def test_cylinder_storage_snapshot_sees_carrier_identity():
    from anygeometry.r4_published_span import stored_geometry

    def build():
        first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 4., 0., 2.)
        second = Cylinder((0., 0., 1.), (1., 0., 0.), (0., 1., 0.), .5, 2., -3.5, 2.2)
        return first, second, CylinderIntersectionCurve(first, second, .4, -.8, 1)

    first, second, curve = build()
    key = stored_geometry(curve)
    assert stored_geometry(curve) == key
    other = CylinderIntersectionCurve(first, build()[1], .4, -.8, 1)
    assert stored_geometry(other) != key                       # numerically equal, but another carrier object


# --- Codex rounds 2 and 3 ----------------------------------------------------------------------------------

def _single_cic_domain(support, lower, upper):
    """A one-face domain (lower curve, generators, upper CylinderIntersectionCurve) with the authored-loops
    certificate ``from_model`` builds for a partial cylinder face."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
    from anygeometry.r4_angular_loop import AngularLoop, AuthoredAngularLoops
    from anygeometry.r4_default_ordering import StoredChart

    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    chart = StoredChart.bind(1, support)
    certificate = AuthoredAngularLoops(chart, loops, tuple(AngularLoop.bind(chart, loop) for loop in loops))
    return MaterialDomain(1, support, loops, _default_partial_trim=(certificate, loops))


def test_both_sine_halves_that_do_not_meet_are_not_a_boundary():
    """Stored anchors that leave a gap at t = 1/2 (here .0177 between the two anchored midpoints) must not
    certify material across the gap: the loop is open there, so the walk refuses instead of answering."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    first = Cylinder((0, 0, -2e6), (0, 0, 1), (1, 0, 0), 1., 4e6, -.5, .98)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), .48, 4.)
    lower = EllipticArc((0, 0, -1), (1, 0, 0), (0, 1, 0), .48, -.98)          # runs back: true generators
    domain = _single_cic_domain(first, lower, CylinderIntersectionCurve(first, second, -.5, .98, 1, "both_sine"))
    v = (2e6+.47)/4e6
    for u in (.49999, .50001):
        with pytest.raises(TrimMembershipRefusal) as caught:
            domain.contains_uv((u, v), 1e-9)
        assert caught.value.predicate == "angular_loop_closure" and "both_sine" in caught.value.reason


def test_fold_gap_is_not_admitted_by_a_widened_band():
    """A query off the support widens the walk's band (QueryTrim adds its offset); a gap of 1.5e-8 between the
    anchored halves refuses at the REQUESTED 1e-8 whatever the offset (the contract: a gap within the requested
    band is the band's; a gap beyond it is an open fold)."""
    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.r4_trim_membership import TrimMembershipRefusal
    from anygeometry.material_arrangement import ArrangementPath

    first = Cylinder((0, 0, -4096), (0, 0, 1), (1, 0, 0), 1., 8192., -.6, 1.2)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), sin(.5), 4., -1., 2.)
    upper = CylinderIntersectionCurve(first, second, -.5, .999999983, 1, "both_sine")
    lower = EllipticArc((0, 0, -1), (1, 0, 0), (0, 1, 0), .499999983-.5, -.999999983)
    loop = tuple(ArrangementPath(c, i+1) for i, c in enumerate((lower, upper)))
    walk = AngularLoop.bind(StoredChart.bind(1, first), loop)
    engine = Canonical(1)
    for offset in (4096., 524288., 2e6):          # the cap is a few ulps of the coordinates: no offset inflates it
        first = Cylinder((0, 0, -offset), (0, 0, 1), (1, 0, 0), 1., 2*offset, -.6, 1.2)
        upper = CylinderIntersectionCurve(first, second, -.5, .999999983, 1, "both_sine")
        loop = tuple(ArrangementPath(c, i+1) for i, c in enumerate((lower, upper)))
        walk = AngularLoop.bind(StoredChart.bind(1, first), loop)
        with pytest.raises(TrimMembershipRefusal) as caught:
            walk.require_fold_continuity(1e-8)
        assert caught.value.predicate == "angular_loop_closure" and "meet within the band" in caught.value.reason
        walk.require_fold_continuity(2e-8)                  # the gap is inside a requested 2e-8 band


def test_fold_continuity_is_the_world_distance_of_the_halves():
    """Design C1 (changed contract, docs/PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md): the two halves of this branch are
    4.0e-6 apart in space but 4.7e-5 apart between the patch points of their lifts on the second carrier's chart.
    Fold continuity is the world distance of the authored curve's halves, independent of the chart: it refuses at
    3e-6 and holds at 5e-6 (the projected measure refused at 5e-6)."""
    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.r4_trim_membership import TrimMembershipRefusal
    from anygeometry.material_arrangement import ArrangementPath

    first = Cylinder((0, -0.006407992821472791, -2e6), (0, 0, 1), (1, 0, 0), .01, 4e6)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), .2, 1., -.1, pi+.2)
    upper = CylinderIntersectionCurve(first, second, .6, .2, 1, "both_sine")
    lower = EllipticArc((.1, 0, 0), (0, .2, 0), (0, 0, .2), 0., pi)
    loop = tuple(ArrangementPath(c, i+1) for i, c in enumerate((lower, upper)))
    walk = AngularLoop.bind(StoredChart.bind(1, second), loop)
    with pytest.raises(TrimMembershipRefusal) as caught:
        walk.require_fold_continuity(3e-6)
    assert caught.value.predicate == "angular_loop_closure" and "both_sine" in caught.value.reason
    walk.require_fold_continuity(5e-6)


def test_neighbour_sector_station_lifts_on_an_ordinary_face():
    """Changed result (owner question 2): the station of a CylinderIntersectionCurve of another sector, read a whole
    turn away, lifts to the representative within half a turn of the face's centre instead of refusing with
    ``station has no unique angular lift``. Planning clips such traces against every adjacent face."""
    from anygeometry.material_arrangement import MaterialDomain

    m, _ = _oblique_shell()
    face = min(m.faces)
    tool = Cylinder((0., 0., 1.), (1., 0., 0.), (0., 1., 0.), .9, 4., 0., 2*pi)
    curve = CylinderIntersectionCurve(m.faces[face].surface, tool, .25+2*pi, .25, 1)
    assert MaterialDomain.from_model(m, face).contains(curve, .5, 1e-9) is True


def test_projected_hole_classification_keeps_the_fold_split():
    """The projected walk (point queries) decides a both_sine slot cap exactly as the published walk does."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_angular_loop import AngularLoop

    m = _slots(LONG)
    domain = MaterialDomain.from_model(m, min(m.faces))
    hole = AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[1])
    assert hole.classify((.5, .32), 1e-8, projected=True) == "Exterior"
    assert hole.classify((.5, .32), 1e-8) == "Exterior"


def test_vanishing_radical_at_the_sector_edge_is_a_typed_refusal():
    """Limit (owner question 3 in the design note): a linear branch whose radical vanishes at the sector edge
    (exact margin -4.6e-17) binds but cannot be enclosed within the band; the walk refuses with a typed
    membership refusal. The interior of the same domain one step inside the edge is decided."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    def domain(a):
        first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2., -a, 2*a)
        tool = Cylinder((0, 0, 1), (1, 0, 0), (0, 1, 0), .5, 2.)
        lower = EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, .1), -a, 2*a)
        return _single_cic_domain(first, lower, CylinderIntersectionCurve(first, tool, a, -2*a, 1))

    assert domain(.4).contains_uv((.5, .375), 1e-8) is True
    assert domain(.4).contains_uv((.5, .1), 1e-8) is False
    with pytest.raises(TrimMembershipRefusal):
        domain(asin(.5)).contains_uv((.5, .375), 1e-8)


def _large_angle_slot(flip):
    """A slot hole on a cylinder whose axis angle is -5.7 rad: the halves of each cap meet to the rounding of angles
    of that size (ulp 8.9e-16 times the radius), which a cap that ignores the angle magnitude would refuse."""
    C, R, e, r = -5.697369953321067, 10.0, 1.5236098139739643, .9265878652046879
    m = GeometryModel()
    s0, span = C-.6, 1.2
    main = Cylinder((0., 0., -10.), (0., 0., 1.), (1., 0., 0.), R, 50., s0, span)
    z0, z1 = -9.9, 39.9
    P = m.add_points([(R*cos(s0), R*sin(s0), z0), (R*cos(s0+span), R*sin(s0+span), z0),
                      (R*cos(s0+span), R*sin(s0+span), z1), (R*cos(s0), R*sin(s0), z1)])
    bot = m.add_curve(P[0], P[1], EllipticArc((0., 0., z0), (R, 0., 0.), (0., R, 0.), s0, span))
    right = m.add_line(P[1], P[2])
    top = m.add_curve(P[3], P[2], EllipticArc((0., 0., z1), (R, 0., 0.), (0., R, 0.), s0, span))
    left = m.add_line(P[0], P[3])
    face = m.add_face_from_loop((OrientedEdge(bot, True), OrientedEdge(right, True), OrientedEdge(top, False),
                                 OrientedEdge(left, False)), surface=main)
    a, b = C+asin((e-r)/R), C+asin((e+r)/R)
    ax, n = (cos(C), sin(C), 0.), (-sin(C), cos(C), 0.)
    h_hi = 1.0607859126374453
    h_lo = h_hi-3.
    p, q, rp, s = m.add_points([(R*cos(t), R*sin(t), hh) for t, hh in ((a, h_lo), (a, h_hi), (b, h_hi), (b, h_lo))])

    def cap(height, sign):
        tool = Cylinder((n[0]*e, n[1]*e, height), ax, n, r, 3*R, 0., 2*pi)
        return CylinderIntersectionCurve(main, tool, a, b-a, sign, "both_sine")
    loop = (OrientedEdge(m.add_line(q, p), False), OrientedEdge(m.add_curve(q, rp, cap(h_hi, 1)), True),
            OrientedEdge(m.add_line(rp, s), True), OrientedEdge(m.add_curve(p, s, cap(h_lo, -1)), False))
    if flip:
        loop = tuple(OrientedEdge(u.edge, not u.forward) for u in reversed(loop))
    trim_face(m, face, (loop,))
    return m, face, C, R


@pytest.mark.parametrize("flip", [False, True])
def test_both_sine_halves_meet_to_the_rounding_of_a_large_angle(flip):
    m, face, C, R = _large_angle_slot(flip)
    for z in (5., -6.):
        assert m.project_to_face_many(face, [(R*cos(C), R*sin(C), z)]) is not None


def test_fold_gap_is_refused_at_a_large_angle_too():
    """A 1.5e-8 gap is an open fold at the requested 1e-8, at every angle and axial offset."""
    for shift, offset in ((6., 4096.), (12., 2e6)):        # a large angle must not amplify an axial offset
        _large_angle_open_fold(shift, offset)


def _large_angle_open_fold(shift, offset):
    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.r4_trim_membership import TrimMembershipRefusal
    from anygeometry.material_arrangement import ArrangementPath

    first = Cylinder((0, 0, -offset), (0, 0, 1), (1, 0, 0), 1., 2*offset, -.6+shift, 1.2)
    c, sn = cos(shift), sin(shift)
    second = Cylinder((0, 0, 0), (c, sn, 0), (-sn, c, 0), sin(.5), 4., -1., 2.)
    upper = CylinderIntersectionCurve(first, second, -.5+shift, .999999983, 1, "both_sine")
    lower = EllipticArc((0, 0, -1), (c, sn, 0), (-sn, c, 0), .499999983-.5, -.999999983)
    loop = tuple(ArrangementPath(c, i+1) for i, c in enumerate((lower, upper)))
    with pytest.raises(TrimMembershipRefusal) as caught:
        AngularLoop.bind(StoredChart.bind(1, first), loop).require_fold_continuity(1e-8)
    assert caught.value.predicate == "angular_loop_closure" and "meet within the band" in caught.value.reason


def test_open_fold_is_refused_at_the_requested_tolerance_not_the_query_widened_band():
    """A query off the support widens the band QueryTrim hands the walk; the continuity of the fold is a property
    of the loop and is checked at the REQUESTED tolerance. Codex confirmation High: an axial offset 2e6, a 1.78e-9
    anchor mismatch, tolerance 1e-9, query moved 1.7e-8 off the support."""
    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_default_ordering import StoredChart
    from anygeometry.r4_trim_membership import TrimMembershipRefusal
    from anygeometry.material_arrangement import ArrangementPath

    offset = 2e6
    first = Cylinder((0, 0, -offset), (0, 0, 1), (1, 0, 0), 1., 2*offset, -.6, 1.2)
    second = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), sin(.5), 4., -1., 2.)
    upper = CylinderIntersectionCurve(first, second, -.5, .9999999979758497, 1, "both_sine")
    lower = EllipticArc((0, 0, -1), (1, 0, 0), (0, 1, 0), .4999999979758497-.5, -.9999999979758497)
    loop = tuple(ArrangementPath(c, i+1) for i, c in enumerate((lower, upper)))
    walk = AngularLoop.bind(StoredChart.bind(1, first), loop)
    with pytest.raises(TrimMembershipRefusal) as caught:
        walk.require_fold_continuity(1e-9)
    assert caught.value.predicate == "angular_loop_closure" and "meet within the band" in caught.value.reason
    walk.require_fold_continuity(1e-6)                       # a loop whose halves meet within the band binds


def test_loop_closure_is_checked_by_the_query_trim_at_the_requested_tolerance():
    """QueryTrim requires every loop closed at the requested tolerance (design C3) before the widened classification;
    the bound regressions are the QueryTrim.verdict tests below (M1, M3, H1)."""
    from anygeometry import r4_query_trim

    calls = []

    class Loop:
        def require_closed(self, tolerance, check=None, *, projected=False):
            calls.append((tolerance, projected))

    r4_query_trim._require_closed((Loop(), (Loop(),)), 3)
    assert calls == [(3, True), (3, True)]


# --- Fold continuity and loop closure contract (docs/PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md): Codex confirmation
# findings on 1ddf116 (H1, M1, M2, M3) and the ANYmesher L9 chart regression.

def _query_trim_face(main, bottom, top, reverse=False, shift=None):
    from anygeometry.r4_query_trim import QueryTrim

    m = GeometryModel()
    points = [tuple(c.evaluate(t)) for c in (bottom, top) for t in (0, 1)]
    if shift is not None:                          # move the top start vertex: a connector gap of |shift|
        points[2] = tuple(a+b for a, b in zip(points[2], shift))
    p, q, v, s = m.add_points(points)
    edges = (m.add_curve(p, q, bottom), m.add_line(q, v), m.add_curve(v, s, top), m.add_line(s, p))
    loop = tuple(OrientedEdge(i, not reverse) for i in (edges[::-1] if reverse else edges))
    return QueryTrim(m, m.add_face_from_loop(loop, surface=main))


def _tilted_slot():
    C, R, k = -5.697369953321067, 10., .05
    e, r = 1.5236098139739643, .9265878652046879
    x, y = cos(C), sin(C)
    a, b = C+asin((e-r)/R), C+asin((e+r)/R)
    main = Cylinder((0, 0, -10), (0, 0, 1), (1, 0, 0), R, 100., C-.6, 1.2)

    def tool(h):
        return Cylinder((8*x-e*y, 8*y+e*x, h), (k*x, k*y, sqrt(1-k*k)), (-y, x, 0.), r, 100., 0., 2*pi)
    top = CylinderIntersectionCurve(main, tool(0.), a, b-a, 1, "both_sine")
    bottom = CylinderIntersectionCurve(main, tool(-3.), b, a-b, -1, "both_sine")
    z = (top.evaluate(0)[2]+bottom.evaluate(1)[2])/2
    return main, bottom, top, (lambda d: ((R+d)*cos(a), (R+d)*sin(a), z)), (lambda d: ((R+d)*cos((a+b)/2),
                                                                                       (R+d)*sin((a+b)/2), z))


@pytest.mark.parametrize("reverse", [False, True])
def test_tilted_slot_keeps_the_requested_fold_tolerance_in_the_narrow_pass(reverse):
    """M1: the narrow pass (tolerance - offset) must not re-decide the fold (gap 1.5e-13) at its own band 1e-13; the
    loop's closure is decided once at the requested 1e-9. Both orientations, through ``QueryTrim.verdict`` (L2)."""
    main, bottom, top, rim, middle = _tilted_slot()
    query = _query_trim_face(main, bottom, top, reverse)
    assert query.verdict(rim(0.), 1e-9) == ("Boundary", True)
    assert query.verdict(rim(9.999e-10), 1e-9) == ("Boundary", True)
    assert query.verdict(middle(0.), 1e-9) == ("Interior", True)
    assert query.verdict(middle(5e-10), 1e-9) == ("Interior", True)


@pytest.mark.parametrize("reverse", [False, True])
def test_open_fold_refusal_survives_reversal(reverse):
    """H1: the reversed edge binds the AUTHORED curve (exact authored anchors), so its fold gap (1.24e-9) is the
    forward one and refuses at 1e-9 in both orientations (the re-rounded reversed copy has a 1.79e-10 gap)."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    C, R, k, h = 9., 1600., .001, .0625
    x, y, d = cos(C), sin(C), sqrt(1-k*k)
    main = Cylinder((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, 270000., C-.3, .6)
    tool = Cylinder((0, 0, -R*d/k), (k*x, k*y, d), (-y, x, 0.), R*sin(h), 2e6, 0., 2*pi)
    top = CylinderIntersectionCurve(main, tool, C-h, 2*h-2**-50, 1, "both_sine")
    bottom = EllipticArc((0, 0, -20000.), (R, 0, 0), (0, R, 0), C+h, -2*h)
    query = _query_trim_face(main, bottom, top, reverse)
    with pytest.raises(TrimMembershipRefusal) as caught:
        query.verdict((R*x, R*y, -15000.), 1e-9)
    assert caught.value.predicate == "angular_loop_closure"
    assert query.verdict((R*x, R*y, -15000.), 2e-9)[0] == "Interior"      # the gap is inside a 2e-9 band


@pytest.mark.parametrize("reverse", [False, True])
def test_connector_closure_is_decided_at_the_requested_tolerance(reverse):
    """M3: a connector gap of 5e-10 is open at the requested 3e-10, also for a query 4e-10 off the support whose
    widened band (7e-10) would cover it, and closed at 6e-10 also for the narrow pass of a query 4e-10 off it."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    main, bottom, top, _rim, middle = _tilted_slot()
    query = _query_trim_face(main, bottom, top, reverse, shift=(0., 0., 5e-10))
    for offset in (0., 4e-10):
        with pytest.raises(TrimMembershipRefusal) as caught:
            query.verdict(middle(offset), 3e-10)
        assert caught.value.predicate == "angular_loop_closure"
    assert query.verdict(middle(0.), 6e-10) == ("Interior", True)
    assert query.verdict(middle(4e-10), 6e-10) == ("Interior", True)


def test_curve_identity_station_does_not_bypass_an_open_fold():
    """M2: on a full-turn chart the loop's CylinderIntersectionCurve spans do not bind (G26-G28 fallbacks). The
    curve-identity shortcut answered Boundary for a station on an open both_sine fold (gap 1.24e-9 at 1e-9); the
    fold contract C1 now holds there too."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import (ArrangementPath, MaterialDomain, _exact_station,
                                                  _exact_station_membership)
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    C, R, k, h = 9., 1600., .001, .0625
    x, y, d = cos(C), sin(C), sqrt(1-k*k)
    main = Cylinder((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, 270000., C-pi, 2*pi)
    tool = Cylinder((0, 0, -R*d/k), (k*x, k*y, d), (-y, x, 0.), R*sin(h), 2e6, 0., 2*pi)
    top = CylinderIntersectionCurve(main, tool, C-h, 2*h-2**-50, 1, "both_sine")
    bottom = EllipticArc((0, 0, -20000.), (R, 0, 0), (0, R, 0), C+h, -2*h)
    edges = (bottom, LinePath(tuple(bottom.evaluate(1)), tuple(top.evaluate(0))), top,
             LinePath(tuple(top.evaluate(1)), tuple(bottom.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    domain = MaterialDomain(1, main, loops)
    chart, uv, radial = _exact_station(domain, top, .25)
    for tolerance in (Fraction(2, 10**9), Fraction(1, 10**9)):
        band = tolerance-radial
        if tolerance > Fraction(15, 10**10):
            assert _exact_station_membership(domain, chart, uv, band, True, top) is True
            continue
        with pytest.raises(TrimMembershipRefusal) as caught:             # was True (Boundary by curve identity)
            _exact_station_membership(domain, chart, uv, band, True, top)
        assert caught.value.predicate == "angular_loop_closure"


def _l9_slot_model():
    """ANYmesher L9 (channel 2026-12-15): one oblique-rim cylinder sector with one axial both_sine slot."""
    m = GeometryModel()
    pitch = pi/4
    low = m.add_points([(cos(a), sin(a), .25*sin(a)) for a in (0., pitch)])
    high = m.add_points([(cos(a), sin(a), 3+.5*cos(a)) for a in (0., pitch)])
    lines = [m.add_line(b, a) if i % 2 else m.add_line(a, b) for i, (a, b) in enumerate(zip(low, high))]
    bottom = m.add_curve(low[0], low[1], EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., .25), 0., pitch))
    main = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 5., 0., pitch)
    top = m.add_curve(high[0], high[1], EllipticArc((0., 0., 3.), (1., 0., .5), (0., 1., 0.), 0., pitch))
    face = m.add_face_from_loop((OrientedEdge(bottom, True), OrientedEdge(lines[1], False),
                                 OrientedEdge(top, False), OrientedEdge(lines[0], False)), surface=main)
    m.add_sheet((face,))
    z, length, radius = 1.6, 1., .155
    a, b = CENTER-asin(radius), CENTER+asin(radius)
    p, q, r, s = m.add_points([(cos(t), sin(t), h) for t, h in ((a, z-length/2), (a, z+length/2), (b, z+length/2),
                                                                  (b, z-length/2))])

    def cap(height, sign):
        tool = Cylinder((0., 0., height), (cos(CENTER), sin(CENTER), 0.), (-sin(CENTER), cos(CENTER), 0.),
                        radius, 2., 0., 2*pi)
        return CylinderIntersectionCurve(main, tool, a, b-a, sign, "both_sine")
    trim_face(m, face, ((OrientedEdge(m.add_line(q, p), False), OrientedEdge(m.add_curve(q, r, cap(z+length/2, 1)), True),
                         OrientedEdge(m.add_line(r, s), True),
                         OrientedEdge(m.add_curve(p, s, cap(z-length/2, -1)), False)),))
    return m


def test_l9_slot_chart_is_accepted():
    """ANYmesher L9: main 1372aae answers this chart query (main's route after the loop bind refused); the loop now
    binds, so hole ownership runs the certified left probe, whose both_sine span must split its fold to be cleared."""
    from anygeometry import query_trimmed_surface_charts

    m = _l9_slot_model()
    uses = [m.handle("face_use", key) for key in m.face_uses]
    result = query_trimmed_surface_charts(m, uses, expected_revision=m.revision)
    assert len(result.charts) == 1


# --- Codex review round 1 on 47866e2 (gap1) ---------------------------------------------------------------------

def _open_fold_domain(reverse):
    """The H1 face (fold gap 1.24e-9) as a MaterialDomain built by ``from_model``."""
    from anygeometry.material_arrangement import MaterialDomain

    C, R, k, h = 9., 1600., .001, .0625
    x, y, d = cos(C), sin(C), sqrt(1-k*k)
    main = Cylinder((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, 270000., C-.3, .6)
    tool = Cylinder((0, 0, -R*d/k), (k*x, k*y, d), (-y, x, 0.), R*sin(h), 2e6, 0., 2*pi)
    top = CylinderIntersectionCurve(main, tool, C-h, 2*h-2**-50, 1, "both_sine")
    bottom = EllipticArc((0, 0, -20000.), (R, 0, 0), (0, R, 0), C+h, -2*h)
    query = _query_trim_face(main, bottom, top, reverse)
    return MaterialDomain.from_model(query.model, query.face_id), top


@pytest.mark.parametrize("reverse", [False, True])
def test_main_route_membership_requires_the_fold(reverse):
    """Codex gap1 r1 High: main's route (an arrangement retry) answered by float parity on a loop whose fold is open
    at the requested tolerance; it now requires design C1 as every other route does."""
    from anygeometry.material_arrangement import _run_in_frame
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    domain, _top = _open_fold_domain(reverse)
    with pytest.raises(TrimMembershipRefusal) as caught:
        _run_in_frame(domain, "main", lambda: domain.contains_loop(domain.boundaries[0], (.5, .13), 1e-9))
    assert caught.value.predicate == "angular_loop_closure"


def test_angular_window_exterior_requires_a_closed_loop():
    """Codex gap1 r1 M2: a chart point beyond the angular window was Exterior before the connector closure check;
    the M3 loop (connector gap 5e-10) is open at 3e-10 for that query too."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    main, bottom, top, _rim, _middle = _tilted_slot()
    query = _query_trim_face(main, bottom, top, shift=(0., 0., 5e-10))
    query._bind()
    _chart, outer, _holes = query._loops
    assert outer.classify((5., .5), 6e-10) == "Exterior"
    with pytest.raises(TrimMembershipRefusal) as caught:
        outer.classify((5., .5), 3e-10)
    assert caught.value.predicate == "angular_loop_closure"


def test_cached_bind_sees_a_changed_parameter_source():
    """Codex gap1 r1 M3: a registered reversed path whose r3 parameter source reads the authored curve forwards is
    refused; a cached bind of the same (mutable) loop must not hide the change."""
    from types import SimpleNamespace

    from anygeometry.r3_source_stations import ParameterSource
    from anygeometry.r4_angular_loop import AngularLoop
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    domain, top = _open_fold_domain(True)
    chart = domain._stored_angular_chart()
    loop = list(domain.boundaries[0])
    AngularLoop.bind(chart, loop)
    index = next(i for i, path in enumerate(loop) if type(path.curve) is CylinderIntersectionCurve)
    loop[index] = SimpleNamespace(curve=loop[index].curve, parameter_source=ParameterSource(top))
    with pytest.raises(TrimMembershipRefusal) as caught:
        AngularLoop.bind(chart, loop)
    assert caught.value.predicate == "angular_loop_source"


def test_unsplit_reversed_copy_keeps_its_provenance_in_the_arrangement():
    """Codex gap1 r1 M4: the arrangement re-made an unsplit edge with ``subcurve(0., 1.)``, losing the registered
    reversed copy; it keeps the registered object now."""
    from anygeometry.material_arrangement import MaterialDomain, arrange_material

    m = _l9_slot_model()
    face = min(m.faces)
    domain = MaterialDomain.from_model(m, face)
    aliases = [alias for alias, _authored in domain._reversals if type(alias) is CylinderIntersectionCurve]
    assert aliases                         # (reversed EllipticArc uses are registered too: section 11)
    arrangement = arrange_material(domain, (), tolerance=1e-9)
    curves = [path.curve for path in arrangement.paths]
    assert all(any(curve is alias for curve in curves) for alias in aliases)


def test_reversed_copy_is_probed_on_its_authored_curve(monkeypatch):
    """Codex gap1 r1 M5: the left probe of a registered reversed copy starts on the authored curve's station (a
    both_sine station at 1/2 then refuses as before: the fold has no single station there)."""
    from anygeometry import r4_angular_loop
    from anygeometry.material_arrangement import MaterialDomain

    m = _l9_slot_model()
    domain = MaterialDomain.from_model(m, min(m.faces))
    chart = domain._stored_angular_chart()
    alias, authored = next(entry for entry in domain._reversals if type(entry[0]) is CylinderIntersectionCurve)
    seen = []
    original = r4_angular_loop.station_uv

    def station_uv(chart, curve, parameter):
        seen.append(curve)
        return original(chart, curve, parameter)
    monkeypatch.setattr(r4_angular_loop, "station_uv", station_uv)
    with pytest.raises(r4_angular_loop.TrimMembershipRefusal):
        r4_angular_loop._left_probe_segment(chart, alias, 1e-9)
    assert seen and seen[0] is authored


# --- Codex review round 2 on ce1aad8 (gap1) ---------------------------------------------------------------------

def _main_route_membership(domain, uv, tolerance):
    from anygeometry.material_arrangement import _run_in_frame

    return _run_in_frame(domain, "main", lambda: domain.contains_loop(domain.boundaries[0], uv, tolerance))


def _slot_middle(domain):
    paths = domain.boundaries[0]
    points = [domain.uv(paths[i].curve, .5) for i in (0, 2)]
    return tuple((a+b)/2 for a, b in zip(*points))


@pytest.mark.parametrize("reverse", [False, True])
def test_main_route_membership_requires_connector_closure(reverse):
    """Codex gap1 r2 High 1: main's route decided float parity on a loop whose connector (gap 5e-10) is open at the
    requested 3e-10; it now requires the loop closed at the requested tolerance (design C3), and still answers at
    6e-10."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    main, bottom, top, _rim, _middle = _tilted_slot()
    query = _query_trim_face(main, bottom, top, reverse, shift=(0., 0., 5e-10))
    domain = MaterialDomain.from_model(query.model, query.face_id)
    uv = _slot_middle(domain)
    with pytest.raises(TrimMembershipRefusal) as caught:
        _main_route_membership(domain, uv, 3e-10)
    assert caught.value.predicate == "angular_loop_closure"
    assert _main_route_membership(domain, uv, 6e-10) is True


@pytest.mark.parametrize("reverse", [False, True])
def test_main_route_cone_support_requires_the_fold(reverse):
    """Codex gap1 r2 High 2: the H1 loop (fold gap 1.24e-9) on a Cone support with equal radii (the same surface)
    skipped the Cylinder-only fold guard of main's route; the fold contract C1 now holds on every support."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.surfaces import Cone
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    C, R, k, h = 9., 1600., .001, .0625
    x, y, d = cos(C), sin(C), sqrt(1-k*k)
    main = Cylinder((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, 270000., C-.3, .6)
    tool = Cylinder((0, 0, -R*d/k), (k*x, k*y, d), (-y, x, 0.), R*sin(h), 2e6, 0., 2*pi)
    top = CylinderIntersectionCurve(main, tool, C-h, 2*h-2**-50, 1, "both_sine")
    bottom = EllipticArc((0, 0, -20000.), (R, 0, 0), (0, R, 0), C+h, -2*h)
    cone = Cone((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, R, 270000., C-.3, .6)
    query = _query_trim_face(cone, bottom, top, reverse)
    domain = MaterialDomain.from_model(query.model, query.face_id)
    with pytest.raises(GeometryError) as caught:
        _main_route_membership(domain, _slot_middle(domain), 1e-9)
    assert getattr(caught.value, "predicate", None) in ("angular_loop_closure", "angular_loop_source")


def test_cached_bind_sees_a_changed_reversal_direction():
    """Codex gap1 r2 L7, design section 13: a reversed path's direction is part of its curve (``reversal_of``), so
    the bind snapshot of a reversed copy differs from that of a forward curve with the same stored angles."""
    from dataclasses import replace

    from anygeometry.r4_angular_loop import _registered
    from anygeometry.r4_published_span import stored_geometry

    domain, _top = _open_fold_domain(True)
    chart = domain._stored_angular_chart()
    alias, authored, direction = next(entry for entry in (_registered(chart, path.curve)
                                                          for path in domain.boundaries[0]) if entry)
    assert direction and alias.reversal_of is authored
    assert stored_geometry(alias) != stored_geometry(replace(alias, reversal_of=None))


@pytest.mark.parametrize("hole", [False, True])
def test_float_cycle_probe_reads_the_authored_curve(monkeypatch, hole):
    """Codex gap1 r2 M3: the float-route cycle probe (and hole-ownership probe) evaluated the midpoint and tangent of
    a registered reversed copy; it now reads the authored curve (t -> 1 - t, tangent negated)."""
    import numpy as np

    import anygeometry.material_arrangement as arrangement
    from anygeometry.material_arrangement import MaterialDomain, _float_cycle, _float_material_cells
    from anygeometry.r4_angular_loop import _registered

    main, bottom, top, _rim, _middle = _tilted_slot()
    query = _query_trim_face(main, bottom, top, True)
    domain = MaterialDomain.from_model(query.model, query.face_id)
    paths = domain.boundaries[0]
    chart = domain._stored_angular_chart()
    first = next(i for i, path in enumerate(paths) if _registered(chart, path.curve) is not None)
    alias, authored, _direction = _registered(chart, paths[first].curve)
    edges = list(paths)
    chain = [(index % len(paths), True) for index in range(first, first+len(paths))]
    seen = []
    uv, tangent = MaterialDomain.uv, MaterialDomain.tangent
    monkeypatch.setattr(MaterialDomain, "uv", lambda self, curve, t: (seen.append((curve, t)), uv(self, curve, t))[1])
    monkeypatch.setattr(MaterialDomain, "tangent",
                        lambda self, curve, t: (seen.append((curve, t)), tangent(self, curve, t))[1])
    monkeypatch.setattr(arrangement, "_on_main_route", lambda _domain: True)
    if hole:
        loop = tuple(paths[index] for index, _ in chain)
        try:
            _float_material_cells(domain, [(chain, domain.boundaries[0], 1.), (chain, loop, -1.)], 1e-9, 1e-6)
        except GeometryError:
            pass
    else:
        _float_cycle(domain, edges, chain, 1e-9, 1e-6)
    probes = [curve for curve, t in seen if t == .5]
    # Design section 13: the probe reads the reversed copy, whose midpoint and tangent are the authored curve's
    # (t -> 1 - t, tangent negated), bit for bit.
    assert probes and all(curve in (authored, alias) for curve in probes)
    assert np.array_equal(uv(domain, alias, .5), uv(domain, authored, .5))
    assert np.array_equal(tangent(domain, alias, .5), -tangent(domain, authored, .5))


# --- Owner decision 2026-12-16 (Codex gap1 r3): the closure contract on every route and angular support ----------
# Routes that accept a loop: main's route (forced retry), the standalone fallback (G25-G28, ``_main_loop_answer``),
# the curve-identity shortcut (``_exact_station_membership``), the QueryTrim narrow pass, the angular-window
# Exterior and generated arrangement cycles. Supports: a partial Cylinder, a full-turn Cylinder and a Cone with equal
# radii (the same surface). Fixture: the H1 face (authored fold gap 1.24e-9, its reversed copy 1.79e-10) at 1e-9.

_SUPPORTS = ("partial", "full", "cone")


def _h1_support(kind):
    from anygeometry.surfaces import Cone

    C, R = 9., 1600.
    if kind == "cone":
        return Cone((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, R, 270000., C-.3, .6)
    start, sweep = (C-pi, 2*pi) if kind == "full" else (C-.3, .6)
    return Cylinder((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, 270000., start, sweep)


def _h1_curves():
    C, R, k, h = 9., 1600., .001, .0625
    x, y, d = cos(C), sin(C), sqrt(1-k*k)
    main = Cylinder((0, 0, -50000.), (0, 0, 1), (1, 0, 0), R, 270000., C-.3, .6)
    tool = Cylinder((0, 0, -R*d/k), (k*x, k*y, d), (-y, x, 0.), R*sin(h), 2e6, 0., 2*pi)
    top = CylinderIntersectionCurve(main, tool, C-h, 2*h-2**-50, 1, "both_sine")
    bottom = EllipticArc((0, 0, -20000.), (R, 0, 0), (0, R, 0), C+h, -2*h)
    return bottom, top


def _h1_domain(kind, reverse):
    from anygeometry.material_arrangement import MaterialDomain

    bottom, top = _h1_curves()
    query = _query_trim_face(_h1_support(kind), bottom, top, reverse)
    return query, MaterialDomain.from_model(query.model, query.face_id), top


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", _SUPPORTS)
def test_matrix_main_route_requires_the_authored_fold(kind, reverse):
    from anygeometry.material_arrangement import _run_in_frame
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    _query, domain, _top = _h1_domain(kind, reverse)
    with pytest.raises(TrimMembershipRefusal) as caught:
        _run_in_frame(domain, "main", lambda: domain.contains_loop(domain.boundaries[0], (.5, .13), 1e-9))
    assert caught.value.predicate == "angular_loop_closure"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", _SUPPORTS)
def test_matrix_standalone_fallback_does_not_accept_an_open_authored_fold(kind, reverse):
    """Codex gap1 r3 High: the standalone G26-G28 fallback checked the fold of the reversed copy (closed at 1e-9) and
    answered Boundary on a Cone; it reads the authored curve on every support now and refuses."""
    _query, domain, _top = _h1_domain(kind, reverse)
    loop = domain.boundaries[0]
    for path in loop:
        with pytest.raises(GeometryError):
            domain.contains_loop(loop, domain.uv(path.curve, 0.), 1e-9)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ("partial", "full"))
def test_matrix_curve_identity_shortcut_requires_the_authored_fold(kind, reverse):
    from anygeometry.material_arrangement import _exact_station, _exact_station_membership
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    _query, domain, top = _h1_domain(kind, reverse)
    chart, uv, radial = _exact_station(domain, top, .25)
    with pytest.raises(TrimMembershipRefusal) as caught:
        _exact_station_membership(domain, chart, uv, Fraction(1, 10**9)-radial, True, top, Fraction(1, 10**9))
    assert caught.value.predicate == "angular_loop_closure"


@pytest.mark.parametrize("reverse", [False, True])
def test_matrix_curve_identity_shortcut_is_not_a_cone_route(reverse):
    """The station route needs the query curve's carrier to be the face's own Cylinder (G14): never on a Cone."""
    from anygeometry.material_arrangement import _main_station_answer

    _query, domain, top = _h1_domain("cone", reverse)
    assert _main_station_answer(domain, top, .25, 1e-9, True) is None


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ("full", "cone"))
def test_matrix_query_trim_refuses_an_unbound_fold_loop(kind, reverse):
    """The narrow pass runs on a bound loop only (partial Cylinder: tests above); elsewhere QueryTrim refuses."""
    query, _domain, _top = _h1_domain(kind, reverse)
    R, C = 1600., 9.
    with pytest.raises(GeometryError):
        query.verdict((R*cos(C), R*sin(C), -15000.), 1e-9)


def _fold_free_domain(kind):
    """A face on the H1 support whose own boundary holds no CylinderIntersectionCurve (arcs and generators)."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain

    C, R = 9., 1600.
    lower = EllipticArc((0, 0, -30000.), (R, 0, 0), (0, R, 0), C-.25, .5)
    upper = EllipticArc((0, 0, 120000.), (R, 0, 0), (0, R, 0), C+.25, -.5)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    return MaterialDomain(1, _h1_support(kind), (tuple(ArrangementPath(e, i+1) for i, e in enumerate(edges)),))


@pytest.mark.parametrize("kind", _SUPPORTS)
def test_matrix_generated_cycle_requires_closure_on_main_route(kind):
    """Codex gap1 r3 Medium: a cycle the arrangement generated (here the H1 loop, open fold) inside a fold-free face
    was kept on main's route without its own closure; it is now refused before it is kept. (A cycle traversing the
    trace backwards reads the arrangement's reversed copy, whose own fold is closed: the M5 limit, out of scope.)"""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, _float_cycle, _run_in_frame
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    domain = _fold_free_domain(kind)
    bottom, top = _h1_curves()
    edges = [ArrangementPath(c) for c in (bottom, LinePath(tuple(bottom.evaluate(1)), tuple(top.evaluate(0))), top,
                                           LinePath(tuple(top.evaluate(1)), tuple(bottom.evaluate(0))))]
    chain = [(index, True) for index in range(4)]
    with pytest.raises(TrimMembershipRefusal) as caught:
        _run_in_frame(domain, "main", lambda: _float_cycle(domain, edges, chain, 1e-9, 1e-6))
    assert caught.value.predicate == "angular_loop_closure"


def _tilted_slot_on(kind):
    from anygeometry.surfaces import Cone

    main, bottom, top, rim, middle = _tilted_slot()
    if kind == "cone":
        main = Cone(main.origin, main.axis, main.radial_direction, main.radius, main.radius, main.height,
                    main.start_angle, main.sweep_angle)
    elif kind == "full":
        main = Cylinder(main.origin, main.axis, main.radial_direction, main.radius, main.height,
                        main.start_angle-pi+.6, 2*pi)
    return main, bottom, top


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", _SUPPORTS)
def test_matrix_unbound_loop_closure_is_decided_in_world_space(kind, reverse):
    """Owner decision 2026-12-16: a loop the walk does not bind (full-turn Cylinder, Cone) is answered on main's route
    when its folds and connectors are proved closed in world space at the requested tolerance (no new refusal of a
    closed loop), and refused when a connector (gap 5e-10) is open at 3e-10."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    main, bottom, top = _tilted_slot_on(kind)
    for shift, tolerance, closed in ((None, 1e-9, True), ((0., 0., 5e-10), 3e-10, False), ((0., 0., 5e-10), 6e-10, True)):
        query = _query_trim_face(main, bottom, top, reverse, shift=shift)
        domain = MaterialDomain.from_model(query.model, query.face_id)
        loop = domain.boundaries[0]
        lines = [path.curve for path in loop if type(path.curve) is not CylinderIntersectionCurve]
        uv = tuple((a+b)/2 for a, b in zip(domain.uv(lines[0], .5), domain.uv(lines[1], .5)))
        if closed:
            assert _main_route_membership(domain, uv, tolerance) is True
            continue
        with pytest.raises(TrimMembershipRefusal) as caught:
            _main_route_membership(domain, uv, tolerance)
        assert caught.value.predicate == "angular_loop_closure"


@pytest.mark.parametrize("kind", _SUPPORTS)
def test_matrix_closed_loop_with_a_linear_piece_is_not_refused(kind):
    """Opus review of section 10 (F1): a closed loop holding a both_sine curve next to a ``linear`` CIC piece (an
    interior subcurve, as arrangements make) is closed; its connectors must be enclosed for every CIC
    parameterization, not refused."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain

    main, bottom, top = _tilted_slot_on(kind)
    pieces = [bottom.subcurve(a, b) for a, b in ((0., .2), (.2, .4), (.4, 1.))]
    assert [piece.parameterization for piece in pieces] == ["left_square", "linear", "right_square"]
    edges = (*pieces, LinePath(tuple(bottom.evaluate(1)), tuple(top.evaluate(0))), top,
             LinePath(tuple(top.evaluate(1)), tuple(bottom.evaluate(0))))
    domain = MaterialDomain(1, main, (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),))
    lines = [edges[3], edges[5]]
    uv = tuple((a+b)/2 for a, b in zip(domain.uv(lines[0], .5), domain.uv(lines[1], .5)))
    assert _main_route_membership(domain, uv, 1e-9) is True


# --- Codex review round 4 on d4e854a (gap1) ---------------------------------------------------------------------

def test_main_route_station_fallback_takes_the_default_route():
    """Codex gap1 r4 M2: once a closed unbound loop passes main's closure guard, a station main does not prove fell
    through to ``_contains_default`` inside main's frame, whose interval chart point reached main's float parity
    (untyped ``TypeError``). The fallback runs on the default route: an answer or a typed refusal."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain, _run_in_frame

    main, bottom, top = _tilted_slot_on("full")
    query = _query_trim_face(main, bottom, top)
    domain = MaterialDomain.from_model(query.model, query.face_id)
    line = next(path.curve for path in domain.boundaries[0] if type(path.curve) is LinePath)
    copy = LinePath(tuple(line.start), tuple(line.end))
    try:
        _run_in_frame(domain, "main", lambda: domain.contains(copy, .5, 1e-9))
    except GeometryError:
        pass


def test_generated_cycle_requires_closure_on_an_admitted_partial_face():
    """Codex gap1 r4 M1: on a fold-free partial face with an admitted certificate (contexts off, not main's route),
    a generated cycle reached the float probe without its own closure; the open H1 fold now refuses there too."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, _float_cycle
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    C, R = 9., 1600.
    lower = EllipticArc((0, 0, -30000.), (R, 0, 0), (0, R, 0), C-.25, .5)
    upper = EllipticArc((0, 0, 120000.), (R, 0, 0), (0, R, 0), C-.25, .5)
    query = _query_trim_face(_h1_support("partial"), lower, upper.subcurve(1., 0.))
    domain = MaterialDomain.from_model(query.model, query.face_id)
    assert domain._partial_trim_certificate() is not None
    bottom, top = _h1_curves()
    edges = [ArrangementPath(c) for c in (bottom, LinePath(tuple(bottom.evaluate(1)), tuple(top.evaluate(0))), top,
                                           LinePath(tuple(top.evaluate(1)), tuple(bottom.evaluate(0))))]
    with pytest.raises(TrimMembershipRefusal) as caught:
        _float_cycle(domain, edges, [(index, True) for index in range(4)], 1e-9, 1e-6)
    assert caught.value.predicate == "angular_loop_closure"


def test_world_closure_does_not_depend_on_subdivision():
    """Codex gap1 r4 L: the world closure measure ran every connector of a loop on one arithmetic budget, so a closed
    loop whose return arc is subdivided into many pieces refused; the budget is renewed per connector."""
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain

    main, _bottom, top = _tilted_slot_on("full")
    first, last = top.evaluate(0), top.evaluate(1)
    a, b = top.start_angle, top.start_angle+top.sweep_angle
    z, R, count = first[2]-4., main.radius, 2048
    step = (b-a)/count
    arcs = [EllipticArc((0, 0, z), (R, 0, 0), (0, R, 0), b-i*step, -step) for i in range(count)]
    edges = (top, LinePath(tuple(last), tuple(arcs[0].evaluate(0))), *arcs,
             LinePath(tuple(arcs[-1].evaluate(1)), tuple(first)))
    domain = MaterialDomain(1, main, (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),))
    uv = tuple((p+q)/2 for p, q in zip(domain.uv(edges[1], .5), domain.uv(edges[-1], .5)))
    assert _main_route_membership(domain, uv, 1e-9) is True


# --- Owner decision 2026-12-16 (owner question 8, Codex gap1 r4 High): every reversed path is decided on its
# authored curve. LinePath: the reversed copy is the exact reversal (stored ends swapped). EllipticArc: registered
# like a CylinderIntersectionCurve and read backwards (``_Span.reverse``, ``alias_span``). BezierPath and LineRange
# reverse exactly already. Design section 11.

def _tall_face(main, lift):
    """A face whose ruling at angle b is authored from (b, 2**21) down to (b, lift) while the bottom arc ends at
    height 0: ``subcurve(1., 0.)`` of that ruling starts at height 0 (fl(2**21 + fl(lift - 2**21)) = 0)."""
    from anygeometry.exact_curves import EllipticArc

    a, b, top = 9.-.1, 9.+.1, float(2**21)
    m = GeometryModel()
    p, q, v, s = m.add_points([(cos(a), sin(a), 0.), (cos(b), sin(b), lift), (cos(b), sin(b), top),
                               (cos(a), sin(a), top)])
    bottom = m.add_curve(p, q, EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), a, b-a))
    ruling = m.add_line(v, q)
    upper = m.add_curve(v, s, EllipticArc((0, 0, top), (1, 0, 0), (0, 1, 0), b, a-b))
    back = m.add_line(s, p)
    face = m.add_face_from_loop((OrientedEdge(bottom, True), OrientedEdge(ruling, False), OrientedEdge(upper, True),
                                 OrientedEdge(back, True)), surface=main)
    return m, face, ruling


@pytest.mark.parametrize("kind", _SUPPORTS)
def test_reversed_line_copy_is_the_authored_segment(kind):
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import MaterialDomain

    main = {"partial": Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.**22, 8.5, 1.),
            "full": Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.**22, 9.-pi, 2*pi)}.get(kind)
    if main is None:
        from anygeometry.surfaces import Cone
        main = Cone((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 1., 2.**22, 8.5, 1.)
    model, face, ruling = _tall_face(main, 2.**-34)
    from anygeometry.material_arrangement import freeze_edge

    authored = freeze_edge(model, ruling)
    domain = MaterialDomain.from_model(model, face)
    copy = domain.boundaries[0][1].curve
    assert type(copy) is LinePath
    assert tuple(map(float, copy.start)) == tuple(map(float, authored.end))      # was height 0 (subcurve)
    assert tuple(map(float, copy.end)) == tuple(map(float, authored.start))


def test_reversed_line_connector_is_decided_on_the_authored_segment():
    """The authored ruling ends 2**-34 (5.8e-11) above the bottom arc's end; its re-evaluated reversal met it
    exactly, so membership answered at 2**-35. Decided on the authored segment, the connector is open there."""
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    main = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.**22, 8.5, 1.)
    model, face, _ruling = _tall_face(main, 2.**-34)
    domain = MaterialDomain.from_model(model, face)
    uv = domain.uv(domain.boundaries[0][3].curve, .5)
    uv = (.5, uv[1])
    with pytest.raises(TrimMembershipRefusal) as caught:
        domain.contains_uv(uv, 2.**-35)
    assert caught.value.predicate == "angular_loop_closure"
    assert domain.contains_uv(uv, 1e-10) is True


@pytest.mark.parametrize("kind", ("partial", "full"))
def test_reversed_arc_is_bound_on_the_authored_arc(kind):
    """A reversed EllipticArc use is registered and bound as its authored arc read backwards, its copy's published
    output hulled (``alias_span``); its connector ends are the authored arc's."""
    from anygeometry.exact_predicates import Canonical
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_angular_loop import _path_end, _registered, _station_point

    main = (Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.**22, 8.5, 1.) if kind == "partial"
            else Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.**22, 9.-pi, 2*pi))
    lower = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 9.-.1+2**-40, .2-2**-41)
    upper = EllipticArc((0, 0, 5.), (1, 0, 0), (0, 1, 0), 9.+.1-2**-41, -.2+2**-41)
    query = _query_trim_face(main, lower, upper, True)
    domain = MaterialDomain.from_model(query.model, query.face_id)
    chart = domain._stored_angular_chart()
    arcs = [path for path in domain.boundaries[0] if type(path.curve) is EllipticArc]
    assert arcs and all(_registered(chart, path.curve) is not None for path in arcs)
    engine = Canonical(1)
    for path in arcs:
        authored = _registered(chart, path.curve)[1]
        assert _path_end(engine, chart, path, False) == _station_point(engine, chart, authored, 1)
        assert _path_end(engine, chart, path, True) == _station_point(engine, chart, authored, 0)


def test_reversed_arc_span_reads_the_authored_arc_backwards():
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_angular_loop import AngularLoop, _Span

    main = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.**22, 8.5, 1.)
    lower = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 9.-.1+2**-40, .2-2**-41)
    upper = EllipticArc((0, 0, 5.), (1, 0, 0), (0, 1, 0), 9.+.1-2**-41, -.2+2**-41)
    query = _query_trim_face(main, lower, upper, True)
    domain = MaterialDomain.from_model(query.model, query.face_id)
    chart = domain._stored_angular_chart()
    walk = AngularLoop._bind(chart, domain.boundaries[0])
    arcs = [span for span in walk.spans if span.kind == "ellipse"]
    assert len(arcs) == 2 and all(span.reverse and span.alias_span is not None for span in arcs)
    engine = Canonical(1)
    for span in arcs:
        authored = _Span.bind(chart, span.source)
        for t in (0, 1):
            inside = span._points(engine, Box(t, t))[1]
            exact = authored._points(engine, Box(1-t, 1-t))[1]
            assert all(a.lo <= b.lo and b.hi <= a.hi for a, b in zip(inside, exact))


def _reversed_arc_face(reverse):
    main = Cylinder((0, 0, -1), (0, 0, 1), (1, 0, 0), 1., 2.**22, 8.5, 1.)
    lower = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 9.-.1+2**-40, .2-2**-41)
    upper = EllipticArc((0, 0, 5.), (1, 0, 0), (0, 1, 0), 9.+.1-2**-41, -.2+2**-41)
    return _query_trim_face(main, lower, upper, reverse), upper


def test_reversed_arc_span_has_no_forward_far_record():
    """Opus section 11 review F1: the far-run record read a reversed arc span's authored source forwards (its ends
    swapped). Design section 13: the record of a reversed span holds the walk's own end points at t = 0 and 1."""
    from anygeometry.exact_predicates import Canonical
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_angular_loop import AngularLoop, _chart_envelope, _far_record

    query, _upper = _reversed_arc_face(True)
    domain = MaterialDomain.from_model(query.model, query.face_id)
    chart = domain._stored_angular_chart()
    walk = AngularLoop._bind(chart, domain.boundaries[0])
    envelope = _chart_envelope(chart)
    engine = Canonical(1)
    reversed_spans = [span for span in walk.spans if span.reverse]
    assert reversed_spans
    for span in reversed_spans:
        record = _far_record(span, envelope)
        assert record is not None
        for t, (box, _error) in enumerate(record.ends):
            point, other = (span._points(engine, engine.box(value))[1] for value in (t, 1-t))
            assert all(b.lo <= c.lo and c.hi <= b.hi for b, c in zip(box, point, strict=True))
            assert not all(b.lo <= c.lo and c.hi <= b.hi for b, c in zip(box, other, strict=True))   # not swapped


@pytest.mark.parametrize("reverse", [False, True])
def test_reversed_arc_rim_point_keeps_the_boundary_answer(reverse):
    """Opus section 11 review F2: the QueryTrim witness guessed on a reversed arc's authored curve forwards and
    missed; a point on the rim arc is Boundary in both orientations."""
    query, upper = _reversed_arc_face(reverse)
    for t in (.25, .5):
        assert query.verdict(tuple(upper.evaluate(t)), 1e-9)[0] == "Boundary"


def test_projected_exact_spans_drop_the_reversed_copy():
    """Codex gap1 r5 M1: the projected (exact) spans dropped the published output but kept the reversed copy's hull
    (its published points too), a refusal a forward arc of the same geometry does not have."""
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_angular_loop import AngularLoop

    forward, _upper = _reversed_arc_face(False)
    backward, _upper = _reversed_arc_face(True)
    engine = Canonical(1)
    ends = []
    for query in (forward, backward):
        domain = MaterialDomain.from_model(query.model, query.face_id)
        walk = AngularLoop._bind(domain._stored_angular_chart(), domain.boundaries[0])
        spans = walk._chain(engine, None, True)
        reversed_spans = [span for span in spans if span.reverse]
        assert all(span.alias_span is None for span in reversed_spans)
        arcs = [span for span in spans if span.kind == "ellipse"]
        ends.append(sorted(tuple((b.lo, b.hi) for b in span._points(engine, Box(t, t))[1])
                           for span in arcs for t in (0, 1)))
    assert ends[0] == ends[1]                      # the same exact geometry, either orientation
