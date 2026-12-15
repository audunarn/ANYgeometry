"""Tripod hub: three equal-radius cylinders with coplanar crossing axes, mutually tangent at two points.

Fixture ``_hub_tangency_fixture.hub``: the centre section of a floating tripod, the three crossbeams
cut square 1 m past their hub seams, with the hub seams and longitudinal webs (see the module).  At
the hub axis points (0, 0, zc +- R) every pair of crossbeam cylinders touches tangentially, the
three hub seam ellipses meet, and the webs on the top and bottom skin seams end.  In the stored
doubles these contacts are exact double points: the exact rational discriminant of every
cylinder pair's fold equation is zero (pinned below), so a correct kernel has one vertex there.

Before the fix the cylinder/cylinder branch ending at such a node was evaluated through the
cancelling discriminant b^2 - 4ac: every parameter within about 1e-6 of the node was displaced
by up to sqrt(rounding) (7.95e-8 m for R = 6, tolerance 1e-9), and its interval enclosure was
3.8e-6 m wide however short the piece.  The displaced points produced a spurious web/seam
junction 7.95e-8 m from the bottom vertex ("arrangement contains an unresolved bridge"); the
loose enclosure kept 1e-14 m branch pieces at the node unmerged ("unresolved closed or degenerate
arrangement edge").  Which dimensions passed was luck of rounding.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import plan_intersections
from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.exact_curves import CylinderIntersectionCurve

from _hub_tangency_fixture import hub


def _prepare(**options):
    model, faces = hub(**options)
    return model, faces, plan_intersections(model, tuple(model.faces), policy="connect")


def _no_stub_edges(plan, tolerance=1e-9):
    for arrangement in plan.arrangements:
        for path in arrangement.paths:
            assert np.linalg.norm(path.curve.evaluate(0.) - path.curve.evaluate(1.)) > 1e3 * tolerance, (
                arrangement.face_id, path)


# ---- (a), (b): the owner's centre-section cut, one web on the bottom / top skin seam of arm 1

@pytest.mark.parametrize("webs", ["bottom", "top"])
def test_hub_point_with_a_seam_web_prepares(webs):
    _model, _faces, plan = _prepare(webs=webs, web_arms=(0,))
    _no_stub_edges(plan)


# ---- (c): dimension sweep (R, zc); 6.5 / 15.5, 5 / 12 and 6.3 / 14.7 passed before only by rounding luck

SWEEP = [(6.0, 14.0), (6.5, 15.5), (5.0, 12.0), (6.0, 15.0), (7.0, 16.5), (3.1, 9.9), (6.3, 14.7),
         (6.0, 14.000000000000002)]


@pytest.mark.parametrize("radius, zc", SWEEP)
@pytest.mark.parametrize("webs", ["bottom", "top"])
def test_hub_dimension_sweep_prepares(radius, zc, webs):
    _model, _faces, plan = _prepare(radius=radius, zc=zc, webs=webs, web_arms=(0,))
    _no_stub_edges(plan)


@pytest.mark.parametrize("rotation", ["rational", "float"])
@pytest.mark.parametrize("radius, zc", [(6.0, 14.0), (7.0, 16.5)])
def test_hub_skins_alone_prepare(rotation, radius, zc):
    _model, _faces, plan = _prepare(radius=radius, zc=zc, webs="none", rotation=rotation)
    _no_stub_edges(plan)


def test_float_rotated_hub_with_a_seam_web_prepares():
    _model, _faces, plan = _prepare(webs="bottom", web_arms=(0,), rotation="float")
    _no_stub_edges(plan)


# ---- the node itself: exact double in the stored doubles, accurate evaluation and enclosure

def _exact_fold_sign(first, second, sign):
    """Exact sign of nc^2 + ns^2 - (n0 - sign |a1 x a2| r2)^2 for the stored doubles (zero: exact double)."""
    q = lambda vector: [Fraction(float(value)) for value in vector]
    o1, a1, e1 = q(first.origin), q(first.axis), q(first.radial_direction)
    o2, a2 = q(second.origin), q(second.axis)
    e2 = q(np.cross(first.axis, first.radial_direction))
    cross = lambda u, v: [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    dot = lambda u, v: sum(x*y for x, y in zip(u, v))
    c = cross(a1, a2)
    r1, r2 = Fraction(float(first.radius)), Fraction(float(second.radius))
    n0, m2 = dot([x-y for x, y in zip(o1, o2)], c), dot(c, c)
    nc, ns = r1*dot(e1, c), r1*dot(e2, c)
    rational, factor = nc*nc+ns*ns-n0*n0-m2*r2*r2, 2*sign*n0*r2
    signum = lambda value: (value > 0) - (value < 0)
    if factor == 0 or signum(rational) in (0, signum(factor)):
        return signum(rational) or signum(factor)
    left, right = rational*rational, factor*factor*m2
    return signum(rational) if left > right else signum(factor) if left < right else 0


def _crossbeams(rotation="rational", radius=6.0, zc=14.0):
    model, faces = hub(radius=radius, zc=zc, webs="none", rotation=rotation)
    return [model.faces[face].surface for face in faces["skins"][::2]]


@pytest.mark.parametrize("rotation", ["rational", "float"])
def test_hub_contacts_are_exact_doubles_in_the_stored_doubles(rotation):
    beams = _crossbeams(rotation)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert {_exact_fold_sign(beams[i], beams[j], sign) for sign in (-1, 1)} == {0}


def _node_branches(rotation="rational"):
    """Arm-1 x arm-2 branch pieces that end at the bottom hub node (0, 0, zc - R)."""
    first, second = _crossbeams(rotation)[:2]
    node = np.array((0., 0., 8.))
    result = []
    for curve in cylinder_cylinder_support(first, second, tolerance=1e-9).curves:
        if not isinstance(curve, CylinderIntersectionCurve):
            continue
        for end in (0., 1.):
            if np.linalg.norm(curve.evaluate(end) - node) < 1e-12:
                result.append((curve, end))
    assert result
    return result, node


def _plane_distance(point, node):
    """Distance from the union of the two bisector planes (the exact intersection ellipses' planes)."""
    offset = point - node
    planes = [np.array((-math.sin(a), math.cos(a), 0.)) for a in (math.pi / 3., 5. * math.pi / 6.)]
    return min(abs(float(offset @ normal)) for normal in planes)


@pytest.mark.parametrize("rotation", ["rational", "float"])
def test_branch_is_accurate_next_to_a_double_node(rotation):
    branches, node = _node_branches(rotation)
    for curve, end in branches:
        for step in (1e-16, 1e-15, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5):
            t = end + (step if end == 0. else -step)
            point = curve.evaluate(t)
            # On the exact intersection: within rounding of one of the two bisector-plane ellipses.
            assert _plane_distance(point, node) <= 1e-13, (step, point)


@pytest.mark.parametrize("rotation", ["rational", "float"])
def test_branch_enclosure_is_tight_next_to_a_double_node(rotation):
    branches, _node = _node_branches(rotation)
    for curve, end in branches:
        for step in (1e-14, 1e-12, 1e-10):
            piece = curve.subcurve(end, end + (step if end == 0. else -step))
            lo, hi = piece.bounds()
            chord = np.linalg.norm(piece.evaluate(1.) - piece.evaluate(0.))
            # A few chords plus the node-angle slack (~1e-12 m), not sqrt(rounding) (3.8e-6 m before the fix).
            assert np.linalg.norm(hi - lo) <= 4 * chord + 1e-11, (step, chord, hi - lo)


# ---- one certified double fold plus a simple fold: a large pipe with a small one tangent inside it

def _offset_pipes():
    """x-pipe r = 2 and y-pipe r = 1 with axes 1 apart in z: internally tangent at (0, 0, -2) (fold
    sign -1 is an exact double); the other fold is simple (square charts at theta = pi/2, 3 pi/2)."""
    from anygeometry.surfaces import Cylinder
    big = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., -1.), 2., 8.)
    small = Cylinder((0., -4., -1.), (0., 1., 0.), (1., 0., 0.), 1., 8.)
    curves = [c for c in cylinder_cylinder_support(big, small, tolerance=1e-9).curves
              if isinstance(c, CylinderIntersectionCurve)]
    assert {c.parameterization for c in curves} >= {"linear", "left_square", "right_square"}
    return big, small, curves


def test_offset_pipes_have_one_exact_double_fold():
    big, small, _curves = _offset_pipes()
    assert _exact_fold_sign(big, small, -1) == 0 and _exact_fold_sign(big, small, 1) != 0


def test_one_double_pair_is_accurate_next_to_its_node():
    # On the big pipe y = 2 sin(theta), z = -2 cos(theta); on the small one x^2 + (z + 1)^2 = 1, so
    # |x| = 2 sqrt(2) |sin(theta / 2)| sqrt(cos(theta)) without cancellation near the node theta = 0.
    # (The reference is ill-conditioned at the simple folds, so only the node zone is checked; there the
    # worst error was 1.65e-8 before the fix and 1.0e-15 after it, on every chart.)
    _big, _small, curves = _offset_pipes()
    checked = 0
    for curve in curves:
        for t in np.concatenate([np.logspace(-16, -.3, 60), 1 - np.logspace(-16, -.3, 60)]):
            x, y, z = curve.evaluate(t)
            theta = math.atan2(y, -z)
            if abs(math.remainder(theta, math.tau)) > .3:
                continue
            checked += 1
            exact = 2 * math.sqrt(2.) * abs(math.sin(.5 * theta)) * math.sqrt(math.cos(theta))
            assert abs(abs(x) - exact) <= 1e-14, (curve.parameterization, t, x, exact)
    assert checked > 100


@pytest.mark.parametrize("rotation", ["rational", "float"])
def test_branch_tangent_is_accurate_next_to_a_double_node(rotation):
    # Each branch lies in a vertical bisector plane, so its tangent's horizontal part is along that plane.
    # Before the fix the 0/0 quotient -(db z + dc) / root turned it by up to 60 degrees within 1e-8 of the node.
    branches, node = _node_branches(rotation)
    for curve, end in branches:
        far = curve.evaluate(.5) - node
        plane = far[:2] / np.linalg.norm(far[:2])
        for step in (0., 1e-16, 1e-15, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3):
            derivative = curve.derivative(end + (step if end == 0. else -step))
            unit = derivative[:2] / np.linalg.norm(derivative[:2])
            assert abs(unit[0] * plane[1] - unit[1] * plane[0]) <= 1e-13, (step, derivative)


# ---- Codex review round 1 regressions

def test_far_apart_origins_do_not_certify_a_node():
    # Coplanar equal-radius axes whose elimination chart puts its fold 2.2e-6 (half-angle chart) away from
    # the node: certification must fail (an empty search window is not agreement).
    from anygeometry.analytic_supports import _certified_nodes
    from anygeometry.surfaces import Cylinder
    L = 1e11
    first = Cylinder((-4., 0., 14.), (1., 0., 0.), (0., 0., 1.), 6., 8.)
    second = Cylinder((-L / 2, L * math.sqrt(3.) / 2, 14.), (-.5, math.sqrt(3.) / 2, 0.), (0., 0., 1.), 6., 8.)
    assert _certified_nodes(first, second) == {}
    # ... while the hub and the offset pipes stay certified
    big, small, _curves = _offset_pipes()
    assert set(_certified_nodes(big, small)) == {-1}
    beams = _crossbeams()
    assert set(_certified_nodes(beams[0], beams[1])) == {-1, 1}


def _sampled_contained(curve, lower, upper):
    lo, hi = curve.bounds(lower, upper)
    for t in np.linspace(lower, upper, 33):
        point = curve.evaluate(t)
        assert np.all(lo <= point) and np.all(point <= hi), (curve.parameterization, lower, upper, t, point, lo, hi)


@pytest.mark.parametrize("fixture", ["hub", "pipes", "oblique"])
def test_bounds_contain_evaluated_points_near_chart_ends(fixture):
    curves = ([curve for curve, _end in _node_branches()[0]] if fixture == "hub"
              else _offset_pipes()[2] if fixture == "pipes" else _oblique_pipes()[2])
    for curve in curves:
        for step in (1e-15, 1e-12, 1e-9, 1e-6, 1e-3):
            _sampled_contained(curve, 0., step)
            _sampled_contained(curve, 1. - step, 1.)


def _oblique_pipes(tilt=.3):
    """The offset pipes with the small pipe's axis turned by ``tilt`` in the horizontal plane: the node stays
    an exact double (|a1 x a2| = cos(tilt) enters every term exactly) and a square chart starts at it."""
    from anygeometry.surfaces import Cylinder
    big = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., -1.), 2., 8.)
    axis = (math.sin(tilt), math.cos(tilt), 0.)
    small = Cylinder((-4. * axis[0], -4. * axis[1], -1.), axis, (math.cos(tilt), -math.sin(tilt), 0.), 1., 8.)
    curves = [c for c in cylinder_cylinder_support(big, small, tolerance=1e-9).curves
              if isinstance(c, CylinderIntersectionCurve)]
    return big, small, curves


def _forward_difference(function, t, step):
    """Second-order one-sided difference that stays inside [0, 1]."""
    sign = 1. if t + 2 * step <= 1. else -1.
    h = sign * step
    return sign * (-3 * function(t) + 4 * function(t + h) - function(t + 2 * h)) / (2 * step)


@pytest.mark.parametrize("fixture", ["pipes", "oblique"])
def test_first_derivative_is_accurate_on_every_chart_next_to_the_node(fixture):
    _big, _small, curves = _offset_pipes() if fixture == "pipes" else _oblique_pipes()
    checked = 0
    for curve in curves:
        for end in (0., 1.):
            if np.linalg.norm(curve.evaluate(end) - np.array((0., 0., -2.))) > 1e-12:
                continue
            for step in (1e-14, 1e-11, 1e-8):
                t = end + (step if end == 0. else -step)
                reference = _forward_difference(curve.evaluate, t, 1e-6)
                derivative = curve.derivative(t)
                assert np.linalg.norm(derivative - reference) <= 1e-6 * np.linalg.norm(reference), (
                    curve.parameterization, t, derivative, reference)
                checked += 1
    assert checked >= 6


def test_second_derivative_is_bounded_and_accurate_next_to_a_double_node():
    branches, _node = _node_branches()
    for curve, end in branches:
        for step in (1e-12, 1e-9, 1e-6):
            t = end + (step if end == 0. else -step)
            second = curve.second_derivative(t)
            reference = _forward_difference(curve.derivative, t, 1e-6)
            assert np.linalg.norm(second - reference) <= 1e-5 * max(1., np.linalg.norm(reference)), (
                t, second, reference)


_TRANSFORMED = pytest.mark.xfail(strict=True, reason=(
    "Out of the node contract: a transformed branch keeps main's path; its elimination chart rationalizes "
    "separately rounded world numerators, so a tangent plane's double root at the node splits by "
    "O(sqrt(eps)) or vanishes (pre-existing on main; needs a certified transformed-chart deflation)"))


@pytest.mark.parametrize("shift", [pytest.param(-.3, marks=_TRANSFORMED), pytest.param(3.1, marks=_TRANSFORMED), 0.])
def test_tangent_plane_roots_at_a_node_are_the_node_for_transformed_branches(shift):
    # The plane z = zc - R + shift is tangent to the (translated) branch at its node: its only root near the
    # node is the node itself, not points 1.2e-7 m away (nor no root at all).
    from anygeometry.arrangement_geometry import plane_roots
    branches, node = _node_branches()
    matrix = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., shift), (0., 0., 0., 1.))
    for curve, end in branches:
        moved = curve.transformed(matrix)
        target = node + (0., 0., shift)
        roots = plane_roots(moved, np.array((0., 0., 1.)), float(target[2]), tolerance=1e-9)
        near = [t for t in roots if np.linalg.norm(moved.evaluate(t) - target) < 1e-3]
        assert near, (shift, end, roots)
        for t in near:
            assert np.linalg.norm(moved.evaluate(t) - target) <= 1e-12, (shift, end, t, moved.evaluate(t))


# ---- Codex review round 2 regressions (narrowed contract: node treatment on untransformed charts with
# moderate angles; every other chart keeps the original path)

def _unit_pair(second_axis=(0., 1., 0.), first_start=0., first_sweep=2 * math.pi, second_radius=1., offset=0.):
    from anygeometry.surfaces import Cylinder
    first = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 8., first_start, first_sweep)
    axis = np.asarray(second_axis, dtype=float)
    second = Cylinder(tuple(-4. * axis + (0., 0., offset)), tuple(axis), (0., 0., 1.), second_radius, 8.)
    return first, second


def _branch(first, second, start, sweep, branch=1, mode="linear", transform=None):
    curve = CylinderIntersectionCurve(first, second, start, sweep, branch, mode)
    return curve if transform is None else curve.transformed(transform)


def test_plane_roots_keep_a_nearby_distinct_crossing_and_add_no_near_miss():
    from anygeometry.arrangement_geometry import plane_roots
    first, second = _unit_pair()
    curve = next(c for c in (_branch(first, second, 0., .5, b) for b in (1, -1))
                 if c.evaluate(.5)[0] > 0)
    delta = 2. ** -22
    normal = np.array((math.tan(.5 * delta), 0., 1.))
    roots = plane_roots(curve, normal / np.linalg.norm(normal), 1. / np.linalg.norm(normal), tolerance=1e-16)
    angles = sorted(curve._angle(np.asarray(roots))[0])
    assert len(angles) == 2 and abs(angles[0]) <= 1e-15 and abs(angles[1] - delta) <= 1e-12, angles
    assert plane_roots(curve, np.array((0., 0., 1.)), 1. + 2. ** -48, tolerance=1e-16) == ()


def test_a_valid_double_beside_a_close_simple_fold_is_certified():
    from anygeometry.analytic_supports import _certified_nodes
    r = 2. ** -10
    first, second = _unit_pair(second_radius=r, offset=1. - r)
    assert -1 in _certified_nodes(first, second) or 1 in _certified_nodes(first, second)
    for curve in (c for c in cylinder_cylinder_support(first, second, tolerance=1e-12).curves
                  if isinstance(c, CylinderIntersectionCurve)):
        for t in (1e-6, 1. - 1e-6):
            x, y, z = curve.evaluate(t)
            # On both cylinders: y = sin(theta), z = cos(theta), and x^2 + (z - 1 + r)^2 = r^2, i.e.
            # |x| = 2 |sin(theta / 2)| sqrt(r - sin^2(theta / 2)) without cancellation.
            assert abs(math.hypot(y, z) - 1.) <= 1e-15
            half = math.sin(.5 * math.atan2(y, z))
            if half * half > .5 * r:
                continue                # next to the simple fold the reference itself is ill-conditioned
            assert abs(abs(x) - 2 * abs(half) * math.sqrt(r - half * half)) <= 1e-15, (t, x)


def test_far_wrapped_charts_keep_points_on_both_cylinders():
    first, second = _unit_pair()
    start = math.tau * 10 ** 8 + .125
    for branch in (1, -1):
        curve = _branch(first, second, start, .5, branch)
        for t in np.linspace(0., 1., 17):
            x, y, z = curve.evaluate(t)
            assert abs(y * y + z * z - 1.) <= 1e-12 and abs(x * x + z * z - 1.) <= 1e-12, (t, x, y, z)


def test_zero_sweep_bounds_of_an_ordinary_pair_are_unchanged():
    # Not a node pair: the original expressions (the evaluated point, one ulp outward) are kept bit for bit.
    from anygeometry.analytic_supports import _certified_nodes
    from anygeometry.surfaces import Cylinder
    first = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 8.)
    second = Cylinder((0., -4., 0.), (0., 1., 0.), (0., 0., 1.), .5, 8.)
    assert _certified_nodes(first, second) == {}
    curve = CylinderIntersectionCurve(first, second, math.pi / 3, math.pi / 3, 1, "both_sine").transformed(
        ((1., 0., 0., -.5), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))
    # A pin, not a fails-before test (Codex's exact round-2 interval did not reproduce here): the zero-sweep
    # hull is gated on node treatment, so an ordinary (and any transformed) chart takes the original expression.
    from anygeometry.exact_curves import _node_treatment
    assert _node_treatment(curve) == ()
    # The interval must be a zero sweep in this runtime's own float angles. Which neighbouring parameters share an
    # angle depends on the platform's np.sin rounding (0.7 ulp on Windows, correctly rounded on glibc for
    # 0.500000000000001), so a fixed pair is not one everywhere (0.4.7 gate class G). The original interval (two
    # parameter ulps) is kept wherever it is one; only where its angles differ are the first neighbouring parameters
    # from 0.500000000000001 up that map to one angle taken. Either way the premise is checked.
    lower, upper = .500000000000001, .5000000000000012
    angles, _ = curve._angle(np.asarray((lower, upper)))
    if angles[0] != angles[1]:
        upper = lower
        for _ in range(64):
            lower, upper = upper, float(np.nextafter(upper, 1.))
            angles, _ = curve._angle(np.asarray((lower, upper)))
            if angles[0] == angles[1]:
                break
    assert lower < upper and angles[0] == angles[1]
    lo, hi = curve.bounds(lower, upper)
    point = curve.evaluate(lower)
    assert np.array_equal(lo, np.nextafter(point, -np.inf)) and np.array_equal(hi, np.nextafter(point, np.inf))


def test_a_node_just_outside_the_chart_does_not_move_its_end():
    from anygeometry.surfaces import Cylinder
    first = Cylinder((-4., 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 8., 2. ** -48, .5)
    second = Cylinder((0., 4., 0.), (0., -1., 0.), (0., 0., 1.), 1., 8.)
    starts = [c.start_angle for c in cylinder_cylinder_support(first, second, tolerance=1e-10).curves
              if isinstance(c, CylinderIntersectionCurve)]
    assert starts and min(starts) >= 2. ** -48, starts


# ---- Codex review round 3 regressions: one node-eligibility decision for supports, charts and constructors

def _internal_tangent_pair(radial_z, start=0., sweep=2 * math.pi):
    """x-pipe r = 13 and a pipe r = 7 whose axis is turned 0.3518 rad in the xy plane, 6 higher: internally
    tangent (fold +1 an exact double: every term carries the same rounded sin of the turn)."""
    from anygeometry.surfaces import Cylinder
    turn = 0.35180855140225564
    first = Cylinder((-30., 0., 0.), (1., 0., 0.), (0., 0., radial_z), 13., 60., start, sweep)
    axis = (math.cos(turn), math.sin(turn), 0.)
    second = Cylinder((-30. * axis[0], -30. * axis[1], 6.), axis, (0., 0., 1.), 7., 60.)
    return first, second


def test_support_events_and_emitted_charts_agree_at_any_turn():
    # One eligibility decision (no angle cutoff): wherever the support is built, no square chart is anchored
    # at a certified node. Beyond four turns this pair's simple folds refuse typed, exactly as on main.
    from anygeometry.analytic_supports import _certified_nodes
    from anygeometry.errors import GeometryError
    for start, end in ((0., 2 * math.pi), (2 * math.pi, 3.9 * math.pi), (6.5 * math.pi, 7.8 * math.pi),
                       (6.5 * math.pi, 8.25 * math.pi)):
        first, second = _internal_tangent_pair(-1., start, end - start)
        nodes = _certified_nodes(first, second)
        assert nodes
        try:
            curves = [c for c in cylinder_cylinder_support(first, second, tolerance=1e-9).curves
                      if isinstance(c, CylinderIntersectionCurve)]
        except GeometryError as error:
            assert end > 4 * math.pi and "regular endpoint is not a discriminant transition" in str(error)
            continue
        assert curves
        for curve in curves:
            for t, kind in ((0., "left_square"), (1., "right_square")):
                if curve.parameterization not in (kind, "both_sine"):
                    continue
                anchor = curve.start_angle + t * curve.sweep_angle
                for node in nodes.values():
                    assert abs(math.remainder(anchor - node.angle, math.tau)) > 1e-6, (start, end, curve)


def test_transformed_node_chart_is_constructed_and_evaluated_like_its_untransformed_chart():
    first, second = _internal_tangent_pair(1.)
    plain = CylinderIntersectionCurve(first, second, 0., .2, 1, "linear")
    shift = ((1., 0., 0., .3), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    moved = CylinderIntersectionCurve(first, second, 0., .2, 1, "linear", shift)
    for t in (0., 1e-12, 1e-9, 1e-6, .5):
        assert np.linalg.norm(moved.evaluate(t) - (plain.evaluate(t) + (.3, 0., 0.))) <= 1e-14
        assert np.linalg.norm(moved.derivative(t) - plain.derivative(t)) <= 1e-12


# ---- Codex review round 4 regressions

def test_batching_does_not_change_a_node_chart_result():
    first, second = _unit_pair()
    curve = _branch(first, second, 4 * math.tau, .2, 1)
    t = 1e-15
    alone, batched = curve.derivative(t), curve.derivative(np.asarray((t, .5)))[0]
    assert np.array_equal(alone, batched), (alone, batched)
    assert np.array_equal(curve.evaluate(t), curve.evaluate(np.asarray((t, .5)))[0])
    lo, hi = curve.bounds(t, t)
    point = curve.evaluate(np.asarray((t, .5)))[0]
    assert np.all(lo <= point) and np.all(point <= hi)


def test_extreme_start_angles_are_constructed_promptly_without_node_treatment():
    import time
    from anygeometry.exact_curves import _node_treatment
    first, second = _unit_pair()
    began = time.perf_counter()
    for branch in (1, -1):
        try:
            curve = _branch(first, second, 1e30, .2, branch)
        except Exception:       # main's own validation may refuse such a chart; it must not hang
            continue
        assert _node_treatment(curve) == ()
    assert time.perf_counter() - began < 5.


def _certificate_off(monkeypatch):
    """R4 E6 slice 3b: switch the nonparallel correspondence certificate off, to check main's legacy path itself."""
    from anygeometry import r4_legacy_nonparallel_cylinders
    # Owner decision 76: the producer publishes through certified_support (the proved record); off = the records as built.
    monkeypatch.setattr(r4_legacy_nonparallel_cylinders, "certified_support",
                        lambda first, second, records, events, transition, *rest: records(events, transition))


def _refused(reason, first, second, **kwargs):
    from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
    with pytest.raises(NonparallelCylinderCertificateRefusal) as caught:
        cylinder_cylinder_support(first, second, **kwargs)
    assert caught.value.reason == reason


def test_a_support_beyond_the_admission_range_keeps_the_original_path(monkeypatch):
    # R4 E6 slice 3b (coordinator row "E6s3 extreme-input tests where main is wrong"): main declines node treatment
    # here although the exact verdict has two double folds; the default route refuses (node identity). Main's
    # original path is still checked with the certificate switched off.
    from anygeometry.exact_curves import _node_treatment
    first, second = _unit_pair(first_start=1e8 * math.tau - .1, first_sweep=.5)
    _refused("node_identity", first, second, tolerance=1e-10)
    _certificate_off(monkeypatch)
    curves = [c for c in cylinder_cylinder_support(first, second, tolerance=1e-10).curves
              if isinstance(c, CylinderIntersectionCurve)]
    assert curves
    for curve in curves:
        assert _node_treatment(curve) == ()
        assert np.all(np.isfinite(curve.derivative(np.linspace(0., 1., 9))))


@pytest.mark.parametrize("order", ["C", "F"])
def test_array_layout_does_not_change_a_far_node_chart(order):
    first, second = _unit_pair()
    curve = _branch(first, second, 1000 * math.tau, .2, 1)
    t = 1e-12
    grid = np.array([[t, .3], [.5, .7]], order=order)
    scalar = curve.evaluate(t)
    points, firsts, seconds = curve.evaluate(grid), curve.derivative(grid), curve.second_derivative(grid)
    for index in np.ndindex(grid.shape):
        value = float(grid[index])
        assert np.array_equal(points[index], curve.evaluate(value)), index
        assert np.array_equal(firsts[index], curve.derivative(value)), index
        assert np.array_equal(seconds[index], curve.second_derivative(value)), index
    lo, hi = curve.bounds(t, t)
    assert np.all(lo <= scalar) and np.all(scalar <= hi)


def test_far_supports_do_not_grow_the_node_cache():
    import anygeometry.exact_curves as exact_curves
    from anygeometry.analytic_supports import _certified_nodes
    beams = _crossbeams()
    assert _certified_nodes(beams[0], beams[1])          # an admitted pair, cached
    before = dict(exact_curves._DOUBLE_NODES)
    first, second = _unit_pair(first_start=1e8 * math.tau - .1, first_sweep=.5)
    for _ in range(exact_curves._BRANCH_CONSTANTS_LIMIT + 64):
        assert _certified_nodes(first, second) == {}    # fresh support descriptors each call
    assert exact_curves._DOUBLE_NODES == before        # nothing added, nothing evicted


def test_batched_points_stay_inside_a_collapsed_angle_bound():
    # Codex round 7: the endpoints of [nextafter(1, 0), 1] round to one angle; the bound must contain the
    # batched evaluation too, not only the scalar one.
    from anygeometry.exact_curves import _node_treatment
    first, second = _crossbeams()[:2]
    for branch in (1, -1):
        curve = CylinderIntersectionCurve(first, second, math.pi, .25, branch, "linear")
        assert _node_treatment(curve)
        t = math.nextafter(1.0, 0.0)
        angles = curve._angle(np.asarray((t, 1.0)))[0]
        assert angles[0] == angles[1]
        lo, hi = curve.bounds(t, 1.0)
        for point in (curve.evaluate(np.asarray((t, 1.0, t))), curve.evaluate(np.asarray((t,))), [curve.evaluate(t)]):
            for value in np.atleast_2d(point):
                assert np.all(lo <= value) and np.all(value <= hi), (branch, value, lo, hi)


def test_collapsed_angle_bounds_stay_finite_under_a_large_transform():
    first, second = _unit_pair()
    curve = _branch(first, second, 0., .5, 1).transformed(((1., 0., 0., 0.), (0., 1e308, 0., 0.),
                                                           (0., 0., 1., 0.), (0., 0., 0., 1.)))
    lo, hi = curve.bounds(.5, .5)
    point = curve.evaluate(.5)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(lo <= point) and np.all(point <= hi)


def test_collapsed_angle_bounds_cover_axial_terms_a_transform_cancels():
    # Codex round 9: a large axial coordinate cancelled by the transform's first row.
    from anygeometry.surfaces import Cylinder
    from anygeometry.exact_curves import _node_treatment
    axis = np.array((3., 4., 0.)) / 5.
    first = Cylinder((0., 0., 0.), tuple(axis), (0., 0., 1.), 1., 4096.)
    second = Cylinder((-2048., 1024., 0.), (1., 0., 0.), (0., 0., 1.), 1., 4096.)
    matrix = ((.8, -.6, 0., 0.), (0., 64., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    for branch in (1, -1):
        curve = CylinderIntersectionCurve(first, second, math.pi, .25, branch, "linear").transformed(matrix)
        assert _node_treatment(curve)
        lower, upper = .125, math.nextafter(.125, 1.)
        angles = curve._angle(np.asarray((lower, upper)))[0]
        assert angles[0] == angles[1]
        lo, hi = curve.bounds(lower, upper)
        for point in curve.evaluate(np.asarray((lower, upper, lower))):
            assert np.all(lo <= point) and np.all(point <= hi), (branch, point, lo, hi)


def test_collapsed_angle_bounds_are_finite_at_extreme_magnitudes():
    # Codex round 10: origins at 1e308 and a 1e-310 row scale must not produce NaN or infinite limits.
    from anygeometry.surfaces import Cylinder
    first = Cylinder((1e308, 0., 0.), (1., 0., 0.), (0., 0., 1.), 1., 8.)
    second = Cylinder((1e308, 0., 0.), (0., 1., 0.), (0., 0., 1.), 1., 8.)
    curve = CylinderIntersectionCurve(first, second, .25, .5, 1, "linear").transformed(
        ((1., 0., 0., 0.), (0., 1e-310, 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))
    point = curve.evaluate(.5)
    lo, hi = curve.bounds(.5, .5)
    assert np.all(np.isfinite(point)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(lo <= point) and np.all(point <= hi)


def _r11_pair():
    from anygeometry.surfaces import Cylinder
    return (Cylinder((0., 0., 64.), (1., 0., 0.), (0., 0., 1.), 1., 8.),
            Cylinder((0., 0., 64.), (1., .0003, 0.), (0., 0., 1.), 1., 8.))


def test_round_11_pair_is_below_the_conditioning_gate():
    # Codex round 11: nearly parallel axes (sin 3e-4) make 2a tiny; evaluate() amplifies its rounding by
    # eps/a. Owner decision 2026-11-19 (A+C): such pairs are outside node treatment and keep main's path.
    from anygeometry.analytic_supports import _certified_nodes
    from anygeometry.exact_curves import _node_treatment
    first, second = _r11_pair()
    assert _certified_nodes(first, second) == {}
    assert _node_treatment(CylinderIntersectionCurve(first, second, .25, .5, 1, "linear")) == ()


def _node_chart_fixtures():
    from anygeometry.surfaces import Cylinder
    axis = np.array((3., 4., 0.)) / 5.
    rotation = ((.8, -.6, 0., 1e4), (.6, .8, 0., 0.), (0., 0., 1., -3.), (0., 0., 0., 1.))
    yield tuple(_crossbeams()[:2]) + (None,)
    yield _unit_pair() + (None,)
    yield _unit_pair() + (rotation,)
    yield (Cylinder((0., 0., 0.), tuple(axis), (0., 0., 1.), 1., 4096.),
           Cylinder((-2048., 1024., 0.), (1., 0., 0.), (0., 0., 1.), 1., 4096.),
           ((.8, -.6, 0., 0.), (0., 64., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))


def test_node_chart_bounds_contain_scalar_and_batched_points_at_any_width():
    # The class behind Codex rounds 7-11: on a node chart every bound, down to a collapsed float angle,
    # contains scalar and batched evaluations of its parameters.
    from anygeometry.exact_curves import _node_treatment
    rng = np.random.default_rng(7)
    checked = 0
    for first, second, matrix in _node_chart_fixtures():
        for start, sweep in ((.25, .5), (math.pi, .25), (0., .5)):
            for branch in (1, -1):
                try:
                    curve = CylinderIntersectionCurve(first, second, start, sweep, branch, "linear")
                except GeometryError:
                    continue
                curve = curve if matrix is None else curve.transformed(matrix)
                if not _node_treatment(curve):
                    continue
                for t in np.concatenate((rng.random(12), (0., .5, .125, math.nextafter(1., 0.)))):
                    for u in (t, math.nextafter(t, 2.), t + 1e-13, t + 1e-9):
                        if u > 1.:
                            continue
                        lo, hi = curve.bounds(t, u)
                        points = np.vstack((curve.evaluate(np.asarray((t, u, t, u, .3)))[:4],
                                            curve.evaluate(t)[None], curve.evaluate(u)[None]))
                        assert np.all(lo <= points) and np.all(points <= hi), (start, sweep, branch, t, u)
                        checked += 1
    assert checked > 1000


# Owner decision 2026-11-19 (A+C): bounds() encloses the exact analytic branch; node treatment is declined, and
# main's path kept bit for bit, for ill-conditioned axial solves and extreme magnitudes.

def _gate_reference_pairs():
    import sys
    from anygeometry.surfaces import Cylinder
    for label, first_axis, second_axis, origin, matrix in (
            ("p1", (1., 1., 0.), (1.00001, 1., 0.), (0., 0., 0.), None),
            ("p2", (1., 0., 0.), (0., 1., 0.), (sys.float_info.max, 0., 0.),
             ((.25, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))):
        first = Cylinder(origin, first_axis, (0., 0., 1.), 1., 8.)
        second = Cylinder(origin, second_axis, (0., 0., 1.), 1., 8.)
        yield label, first, second, matrix


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_gated_pairs_take_the_path_without_node_treatment_bit_for_bit(monkeypatch):
    # Codex round 12 P1 (nearly parallel axes: evaluate() is 2.5e-8 off the exact curve, as on main) and P2 (an
    # origin at the float limit). Both are declined: their results equal those with node treatment switched
    # off entirely (main's expressions), compared on the same runtime.
    from anygeometry import analytic_supports, exact_curves
    from anygeometry.analytic_supports import _certified_nodes

    def results():
        out = []
        for _label, first, second, matrix in _gate_reference_pairs():
            support = cylinder_cylinder_support(first, second)
            out.append(repr(support))
            for branch in (1, -1):
                curve = CylinderIntersectionCurve(first, second, .25, .5, branch, "linear")
                curve = curve if matrix is None else curve.transformed(matrix)
                t = np.asarray((.25, .5, .75))
                out.extend((curve.evaluate(t), curve.derivative(t), curve.second_derivative(t)))
                for lower, upper in ((.5, .5), (.25, .25), (.2, .6), (0., 1.)):
                    out.extend(curve.bounds(lower, upper))
        return out

    for _label, first, second, _matrix in _gate_reference_pairs():
        assert _certified_nodes(first, second) == {}
        # R4 E6 slice 3b: the exact verdict has two double folds that main's gate declines; the default route
        # refuses (node identity). Main's path is compared with the certificate switched off.
        _refused("node_identity", first, second)
    _certificate_off(monkeypatch)
    gated = results()
    exact_curves._DOUBLE_NODES.clear()
    monkeypatch.setattr(exact_curves, "_double_nodes", lambda curve: ())
    off = results()
    assert len(gated) == len(off)
    for left, right in zip(gated, off):
        if isinstance(left, str):
            assert left == right
        else:
            assert np.array_equal(left, right, equal_nan=True)


def _common_origin_pair(second_axis, origin=(0., 0., 0.), radius=1.):
    from anygeometry.surfaces import Cylinder
    return (Cylinder(origin, (1., 0., 0.), (0., 0., 1.), radius, 8.),
            Cylinder(origin, tuple(second_axis), (0., 0., 1.), radius, 8.))


def test_conditioning_gate_admits_down_to_a_sine_square_of_2_to_minus_8():
    from anygeometry.analytic_supports import _certified_nodes
    from anygeometry.exact_curves import _NODE_CONDITION_LIMIT
    assert _NODE_CONDITION_LIMIT == 2.**-8
    for factor, admitted in ((1 + 2**-10, True), (1 - 2**-10, False)):
        sine = math.sqrt(factor * 2.**-8)
        first, second = _common_origin_pair((math.sqrt(1 - sine * sine), sine, 0.))
        assert bool(_certified_nodes(first, second)) is admitted, factor
    # The tripod hub's crossbeams and the other well-conditioned fixtures stay node pairs.
    beams = _crossbeams()
    assert set(_certified_nodes(beams[0], beams[1])) == {-1, 1}
    assert set(_certified_nodes(*_offset_pipes()[:2])) == {-1}


def _exact_point(curve, theta):
    """The exact branch point at the float angle ``theta`` (60 digits), in world coordinates."""
    from decimal import Decimal, localcontext
    with localcontext() as context:
        context.prec = 60
        x = Decimal(float(theta))
        cosine, sine, cterm, sterm, k = Decimal(0), Decimal(0), Decimal(1), x, 0
        while abs(cterm) > Decimal(10)**-58 or abs(sterm) > Decimal(10)**-58:
            cosine, sine, k = cosine + cterm, sine + sterm, k + 1
            cterm, sterm = -cterm*x*x/((2*k-1)*(2*k)), -sterm*x*x/((2*k)*(2*k+1))
        f, g = curve.first, curve.second
        vec = lambda values: [Decimal(float(v)) for v in values]
        dot = lambda u, v: sum(p*q for p, q in zip(u, v))
        a1, e1 = vec(f.axis), vec(f.radial_direction)
        e2 = vec(np.cross(f.axis, f.radial_direction))
        o1, o2, a2 = vec(f.origin), vec(g.origin), vec(g.axis)
        r1, r2 = Decimal(float(f.radius)), Decimal(float(g.radius))
        base = [o1[i] + r1*(cosine*e1[i] + sine*e2[i]) for i in range(3)]
        perp = lambda v: [v[i] - dot(v, a2)/dot(a2, a2)*a2[i] for i in range(3)]
        q, w = perp([base[i] - o2[i] for i in range(3)]), perp(a1)
        a, b, c = dot(w, w), 2*dot(q, w), dot(q, q) - r2*r2
        disc = b*b - 4*a*c
        z = (-b + curve.branch*(disc.sqrt() if disc > 0 else Decimal(0)))/(2*a)
        point = [base[i] + z*a1[i] for i in range(3)]
        matrix = [[Decimal(float(v)) for v in row] for row in curve.transform]
        return [sum(matrix[r][j]*point[j] for j in range(3)) + matrix[r][3] for r in range(3)]


def test_node_chart_bounds_enclose_the_exact_branch_down_to_a_collapsed_angle():
    from decimal import Decimal
    from anygeometry.exact_curves import _node_treatment
    checked = 0
    for first, second, matrix in _node_chart_fixtures():
        for branch in (1, -1):
            curve = CylinderIntersectionCurve(first, second, math.pi, .25, branch, "linear")
            curve = curve if matrix is None else curve.transformed(matrix)
            if not _node_treatment(curve):
                continue
            for t in (0., .125, .5, math.nextafter(1., 0.)):
                for u in (t, math.nextafter(t, 2.), t + 1e-12):
                    if u > 1.:
                        continue
                    lo, hi = curve.bounds(t, u)
                    for parameter in {t, u}:
                        exact = _exact_point(curve, curve._angle(np.asarray(parameter))[0])
                        assert all(Decimal(float(lo[i])) <= exact[i] <= Decimal(float(hi[i])) for i in range(3)), (
                            branch, t, u)
                        checked += 1
    assert checked > 50


def test_node_chart_bound_limits_are_never_nan():
    # Round 12 P2 class: an overflowing limit becomes the infinite limit instead of NaN.
    import sys
    from anygeometry.exact_curves import _node_treatment
    big = sys.float_info.max
    first, second = _unit_pair()
    with np.errstate(over="ignore", invalid="ignore"):
        curve = _branch(first, second, 0., .5, 1).transformed(
            ((1., 0., big / 4, big), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))
        assert _node_treatment(curve)
        for lower, upper in ((.5, .5), (.2, .6)):
            lo, hi = curve.bounds(lower, upper)
            assert not np.any(np.isnan(lo)) and not np.any(np.isnan(hi)) and np.all(lo <= hi)



def _internally_tangent_pair(r1, r2):
    from anygeometry.surfaces import Cylinder
    return (Cylinder((0., 0., 0.), (1., 0., 0.), (0., 0., 1.), r1, 8.),
            Cylinder((0., 0., -(r2 - r1)), (0., 1., 0.), (0., 0., 1.), r2, 8.))


def _gate_corners():
    """(first origin, second origin, r1, r2, admitted) at every corner of the magnitude range L <= 2^64,
    s >= 2^-64, L <= 2^64 s, and one float step beyond each."""
    up, down = (lambda x: math.nextafter(x, math.inf)), (lambda x: math.nextafter(x, 0.))
    big, small = 2.**64, 2.**-64
    corners = []
    # Unequal radii (ratio corners) check the decision only: that fixture is not a valid chart at such ratios.
    for r1, r2 in ((big, 1.), (1., big), (1., small), (small, 1.), (big, down(1.)), (up(small), up(big))):
        corners.append(((0., 0., 0.), r1, r2, max(r1, r2) <= big*min(r1, r2)))
    for r in (1., big, small):
        corners.append(((0., 0., 0.), r, r, True))
    corners += [((0., 0., 0.), up(big), up(big), False), ((0., 0., 0.), down(small), down(small), False),
                ((big, 0., 0.), 1., 1., True), ((up(big), 0., 0.), 1., 1., False),
                ((0., -big, 0.), 1., 1., True), ((0., 0., -up(big)), 1., 1., False),
                ((2.**63, 0., 0.), .5, .5, True), ((2.**63, 0., 0.), down(.5), down(.5), False),
                ((1., 0., 0.), small, small, True), ((up(1.), 0., 0.), small, small, False)]
    return corners


#: Admitted equal-radius corners whose legacy records the R4 E6 slice 3b certificate refuses: (origin, radius): reason.
#: Contract A slice 2 (A6, owner decision 73): at radius 2^-64 the stretch between the two features at one end is
#: below 16 ulp(L), so they are one cut; the record then refuses on its curve order instead of feature separation.
_CORNER_REFUSALS = {
    ((0., 0., 0.), 2.**64): "material_not_covered",
    ((0., 0., 0.), 2.**-64): "curve_order",
    ((2.**64, 0., 0.), 1.): "curve_on_empty_piece",
    ((0., -2.**64, 0.), 1.): "curve_on_empty_piece",
    ((2.**63, 0., 0.), .5): "curve_on_empty_piece",
    ((1., 0., 0.), 2.**-64): "curve_order",
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("origin, r1, r2, admitted", _gate_corners())
def test_magnitude_gate_corners(origin, r1, r2, admitted, monkeypatch):
    # One exhaustive corner test for the conservative magnitude range (coordinator steer after rounds 13-14).
    from decimal import Decimal
    from anygeometry.surfaces import Cylinder
    from anygeometry.exact_curves import _node_conditioned, _node_treatment
    from anygeometry.analytic_supports import _certified_nodes
    shift = np.asarray(origin)
    first = Cylinder(tuple(shift), (1., 0., 0.), (0., 0., 1.), r1, 8.)
    second = Cylinder(tuple(shift + (0., 0., -(r2 - r1))), (0., 1., 0.), (0., 0., 1.), r2, 8.)
    if r1 != r2:
        from anygeometry.exact_curves import _CylinderSupport
        pair = type("Pair", (), {})()
        pair.first, pair.second = _CylinderSupport.from_surface(first), _CylinderSupport.from_surface(second)
        assert _node_conditioned(pair) is admitted
        return
    curve = CylinderIntersectionCurve(first, second, 0., .5, 1, "linear")
    assert _node_conditioned(curve) is admitted
    if not admitted:
        assert _certified_nodes(first, second) == {} and _node_treatment(curve) == ()
        return
    # R4 E6 slice 3b: at these extreme magnitudes (outside the supported range, decision 46) main's records are not
    # the exact intersection and the default route refuses; main's path is still exercised with the certificate off.
    reason = _CORNER_REFUSALS.get((tuple(origin), r1))
    if reason is not None:
        _refused(reason, first, second)
        _certificate_off(monkeypatch)
    for branch in (1, -1):
        curve = CylinderIntersectionCurve(first, second, 0., .5, branch, "linear")
        cylinder_cylinder_support(first, second)
        t = np.asarray((.25, .5, .75))
        for values in (curve.evaluate(t), curve.derivative(t), curve.second_derivative(t)):
            assert np.all(np.isfinite(values))
        for lower, upper in ((.5, .5), (.5, math.nextafter(.5, 1.)), (.2, .6), (0., 1.)):
            lo, hi = curve.bounds(lower, upper)
            assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
            for parameter in (lower, upper):
                exact = _exact_point(curve, curve._angle(np.asarray(parameter))[0])
                assert all(Decimal(float(lo[i])) <= exact[i] <= Decimal(float(hi[i])) for i in range(3))
