"""R4 owner decision 102: with both opt-in contexts on, an undecided or unbound input is a typed refusal, never a crash.

Measured with both contexts forced on (r4-onmeasure-runs/cmp_on8_groups.txt): two library crashes, reproduced here
with the experimental context managers.
1. ``plane_cylinder_support``: a ruling root exactly at pi/4 (the quadrant boundary of every level's sine/cosine
   reduction) let the internal ``_BudgetExhausted`` escape from the finest-level point evaluation.
2. ``_pair_paths`` on coincident cylinders: domains whose faces are not in the given model raised ``KeyError`` in the
   authored-rectangle binding check (and in the retained-cap binding check of the same route).
Switches off: unchanged (the off routes do not reach either site).
"""
import math
import sys
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel
from anygeometry import batch_intersections as batch
from anygeometry.analytic_supports import plane_cylinder_support
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_retained_caps import retained_cylinder_adjacency
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership
from anygeometry.surfaces import Plane
from test_r4_coincident_cylinders import OUTER, SEPARATED, Sectors


def _axial_plane_at_a_quarter_turn():
    cylinder = Cylinder(np.zeros(3), (0., 0., 1.), (1., 0., 0.), 2., 3., 0., .5*np.pi)
    radial = np.asarray((1., 1., 0.))/math.sqrt(2.)
    return Plane(tuple(-3.*radial), tuple(6.*radial), (0., 0., 3.)), cylinder


def test_a_ruling_root_on_a_quadrant_boundary_refuses_typed():
    plane, cylinder = _axial_plane_at_a_quarter_turn()
    with experimental_angular_patch(), pytest.raises(GeometryError, match="undecided at the finest level"):
        plane_cylinder_support(plane, cylinder)
    assert len(plane_cylinder_support(plane, cylinder).segments) == 1      # context off: unchanged


def _foreign_domains():
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    return tuple(MaterialDomain.from_model(fixture.model, face) for face in (a, b))


def test_coincident_cylinder_domains_without_model_faces_refuse_typed():
    domains = _foreign_domains()
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="coincident_rectangle"):
        batch._pair_paths(*domains, GeometryModel(), .01, lambda: None)


def test_the_retained_cap_binding_refuses_domains_without_model_faces():
    domains = _foreign_domains()
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="retained_cap"):
        retained_cylinder_adjacency(GeometryModel(), domains, .01)


# Codex review round 1 (decision 102): three more instances of the classes.

def test_an_unrepresentable_plane_cylinder_output_refuses_typed():
    """Rounding a ruling at x = 2e308 overflowed (OverflowError) before the finiteness check."""
    cylinder = Cylinder((1e308, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e308, 1., -.25, .5)
    with experimental_angular_patch(), pytest.raises(GeometryError, match="nonfinite plane/cylinder output"):
        plane_cylinder_support(Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)), cylinder)


def test_an_algebraic_trim_span_whose_bounds_box_is_undecided_is_added_with_valid_bounds():
    """The level-4 enclosure of the positive denominator over [0, 1] contained zero: _BudgetExhausted from add_curve.
    The split enclosure is a valid one, so the curve is added (a correct result, not a refusal)."""
    from fractions import Fraction

    from anygeometry.algebraic_trim_span import ONE, ZERO, AlgebraicTrimSpan, carrier_world
    from anygeometry.exact_predicates import Box, Canonical
    from anygeometry.rational_conic_span import RationalConicSpan

    carrier = RationalConicSpan((0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0))
    span = AlgebraicTrimSpan(carrier, (ZERO, ONE), Fraction(1, 10**8))
    ends = [tuple(float((box.lo+box.hi)/2) for box in carrier_world(Canonical(4), carrier, Box(t, t)))
            for t in (Fraction(0), Fraction(1))]
    model = GeometryModel()
    start, end = model.add_points(ends)
    edge = model.add_curve(start, end, span)
    low, high = span.bounds()
    samples = span.evaluate(np.linspace(0., 1., 33))
    assert np.all(low <= samples.min(axis=0)) and np.all(samples.max(axis=0) <= high), edge


def test_a_callback_that_removes_a_face_ends_r4_planning_typed():
    """Codex repro: the first cancellation poll removes the second face; the tangent prepass raised KeyError."""
    from anygeometry import plan_intersections
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from test_r4_coincident_cylinders import INNER

    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(INNER, (1, 3), radius=65)
    removed = []

    def cancel():
        if not removed:
            removed.append(b)
            fixture.model.remove_face(b)
        return False
    policy = IntersectionBatchPolicy(max_candidate_pairs=10, cancellation_check=cancel)
    handles = tuple(fixture.model.handle("face", face) for face in (a, b))
    with experimental_trim_membership(), experimental_angular_patch():
        with pytest.raises(GeometryError, match="geometry changed during intersection planning"):
            plan_intersections(fixture.model, handles, policy=policy)
    assert removed == [b]


# Codex review round 2 (decision 102).

def test_an_unrepresentable_plane_cylinder_arc_refuses_typed():
    """Finite arc coefficients whose points are not representable: the arc evaluated to (inf, 0, 0)."""
    cylinder = Cylinder((1e308, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e308, 1., -.25, .5)
    with experimental_angular_patch(), pytest.raises(GeometryError, match="nonfinite plane/cylinder output"):
        plane_cylinder_support(Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), cylinder)


def test_a_callback_that_removes_a_face_inside_a_transaction_ends_r4_planning_typed():
    """The committed revision does not move inside an open transaction; the edit is still seen."""
    from anygeometry import plan_intersections
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from test_r4_coincident_cylinders import INNER

    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(INNER, (1, 3), radius=65)
    removed = []

    def cancel():
        if not removed:
            removed.append(b)
            fixture.model.remove_face(b)
        return False
    policy = IntersectionBatchPolicy(max_candidate_pairs=10, cancellation_check=cancel)
    handles = tuple(fixture.model.handle("face", face) for face in (a, b))
    with pytest.raises(GeometryError, match="geometry changed during intersection planning"):
        with fixture.model.transaction(), experimental_trim_membership(), experimental_angular_patch():
            plan_intersections(fixture.model, handles, policy=policy)
    assert removed == [b]


# Forced-on rerun (decision 102): a nonfinite member support tolerance.

@pytest.mark.parametrize("tolerance", [math.inf, math.nan])
def test_a_nonfinite_support_band_tolerance_refuses_typed(tolerance):
    """test_r4_e2_member_support[...-inf] with the angular patch on: Fraction(inf) raised OverflowError."""
    from anygeometry.r4_support_events import polynomial_support_roots

    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)
    with pytest.raises(GeometryError, match="tolerance must be finite"):
        polynomial_support_roots(((0., 0., 0.), (2., 0., 0.)), support, tolerance, lambda: None)


# Codex review round 3 (decision 102).

def _late_poll_plan(in_transaction_apply):
    """Plan ``_plates`` with both contexts on inside a transaction; add an isolated point on the LAST planner poll."""
    from contextlib import nullcontext

    from anygeometry import apply_intersections, plan_intersections
    from anygeometry.batch_intersections import IntersectionBatchPolicy, to_dict
    from test_batch_intersections import _plates

    def plan(model, faces, callback):
        policy = IntersectionBatchPolicy(max_candidate_pairs=10, cancellation_check=callback)
        return policy, plan_intersections(model, faces, policy=policy)

    polls = []
    model, faces = _plates()
    with model.transaction(), experimental_angular_patch(), experimental_trim_membership():
        plan(model, faces, lambda: polls.append(1) or False)
    last = len(polls)
    assert last > 0
    model, faces = _plates()
    seen = []

    def add_on_last_poll():
        seen.append(1)
        if len(seen) == last:
            model.add_point(100., 100., 100.)
        return False
    with experimental_angular_patch(), experimental_trim_membership():
        with model.transaction():
            policy, stale = plan(model, faces, add_on_last_poll)
            assert len(seen) == last
            assert stale.revision == model.revision                          # the revision does not move ...
            assert stale.source_checksum != to_dict(model)["checksum"]["value"]  # ... but the source did
            if in_transaction_apply:
                with pytest.raises(GeometryError) as raised:
                    apply_intersections(model, stale, policy=policy)
                return model, raised.value
        with pytest.raises(GeometryError) as raised:
            apply_intersections(model, stale, policy=policy)
        return model, raised.value


def test_a_plan_made_stale_on_the_last_poll_inside_a_transaction_is_refused_by_apply():
    """Codex r3 finding 1: the source check precedes the last polls, so a plan can leave planning with a checksum
    that no longer matches the live model. Apply binds the checksum and refuses typed."""
    model, error = _late_poll_plan(in_transaction_apply=True)
    assert "intersection plan source binding changed" in str(error)


def test_a_plan_made_stale_on_the_last_poll_is_refused_after_the_transaction_commits():
    model, error = _late_poll_plan(in_transaction_apply=False)
    assert "intersection plan is stale" in str(error)


def test_an_arc_whose_bounds_overflow_refuses_typed():
    """Codex r3 finding 2: radius float_info.max; the arc's bounds() upper x was +inf (margin overflow)."""
    import sys

    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), sys.float_info.max, 1., -.25, .5)
    with experimental_angular_patch(), np.errstate(all="ignore"), \
            pytest.raises(GeometryError, match="nonfinite plane/cylinder output"):
        plane_cylinder_support(plane, cylinder)


def test_an_arc_whose_derivative_overflows_refuses_typed():
    """Same class (Codex r3 probe): radius 1e308 with sweep 2 gave derivative(0) = (0, inf, 0)."""
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e308, 1., 0., 2.)
    with experimental_angular_patch(), np.errstate(all="ignore"), \
            pytest.raises(GeometryError, match="nonfinite plane/cylinder output"):
        plane_cylinder_support(plane, cylinder)


def test_an_unrepresentable_cylinder_cylinder_root_witness_refuses_typed():
    """Class sweep (Codex r3 finding 2): a nonparallel pair at 1e308 raised OverflowError in world_witness."""
    from anygeometry.analytic_supports import cylinder_cylinder_support

    first = Cylinder((1e308, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e308, 1e308)
    second = Cylinder((1e308, 0., -.25e308), (1., 0., 0.), (0., 1., 0.), .5e308, 1e308)
    with experimental_angular_patch(), np.errstate(all="ignore"),             pytest.raises(GeometryError, match="curve root witness is not finite"):
        cylinder_cylinder_support(first, second)


# Codex review round 4 (decision 102).

_Z0 = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))


@pytest.mark.parametrize("field", ["tolerance", "start_angle"])
@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_a_nonfinite_plane_cylinder_tolerance_or_angle_refuses_typed(field, value):
    """Fraction(inf) / Fraction(nan) raised OverflowError / ValueError in plane_cylinder_geometry."""
    start = value if field == "start_angle" else 0.
    tolerance = value if field == "tolerance" else 1e-10
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., start, 2.)
    with experimental_angular_patch(), pytest.raises(GeometryError, match="must be finite"):
        plane_cylinder_support(_Z0, cylinder, tolerance=tolerance)


def test_a_far_start_angle_that_collapses_the_published_arc_refuses_typed():
    """start 2**56, sweep 2: the double start+sweep equals start, so both published endpoints coincided while the
    error check used the exact sum."""
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 2.**56, 2.)
    with experimental_angular_patch(), pytest.raises(GeometryError, match="positional tolerance"):
        plane_cylinder_support(_Z0, cylinder)


@pytest.mark.parametrize("center", [(0, 0, 0), (2*Fraction(sys.float_info.max), 0, 0)])
def test_a_generated_cap_arc_beyond_the_binary_range_refuses_typed(center):
    """r4_generated_event._output_curve: radius float_info.max published infinite derivative/bounds; a centre beyond
    the binary range raised OverflowError while rounding."""
    from types import SimpleNamespace

    from anygeometry.exact_predicates import Box
    from anygeometry.r4_generated_event import _output_curve

    one, zero = Fraction(1), Fraction(0)
    trim = SimpleNamespace(radius=Fraction(sys.float_info.max), frame=((one, zero, zero), (zero, one, zero)))
    angles = (Box(zero, zero), Box(Fraction(2), Fraction(2)))
    center = tuple(Fraction(x) for x in center)
    with pytest.raises(GeometryError, match="nonfinite plane/cylinder output"):
        _output_curve(trim, center, angles, (zero, Fraction(2)), 1.)


def test_native_cylinder_branch_bounds_that_overflow_refuse_typed():
    """The skew pair of test_r4_native_cylinders scaled by 2**1019 and moved to x = 1.5e308: finite endpoint
    witnesses, but bounds()[1][0] was inf."""
    s, shift = 2.**1019, 1.5e308
    first = Cylinder((shift, 0., -4*s), (0., 0., 1.), (1., 0., 0.), 5*s, 8*s, 0., math.pi/2)
    second = Cylinder((shift-10*s, s, 0.), (1., 0., 0.), (0., 1., 0.), 3*s, 20*s, -1.5, 3.)
    from anygeometry.analytic_supports import cylinder_cylinder_support
    with experimental_angular_patch(), np.errstate(all="ignore"), \
            pytest.raises(GeometryError, match="bounds are not finite"):
        result = cylinder_cylinder_support(first, second, tolerance=1e-10*s)
        for curve in result.curves:                 # old code: returned; the test fails on an infinite bound
            assert np.all(np.isfinite(curve.bounds())), "infinite published bound"
        raise AssertionError("no refusal")


def test_a_native_cylinder_tolerance_beyond_the_binary_range_refuses_typed():
    """Unscaled skew pair with tolerance 10**400 (an int): float(tolerance) raised OverflowError."""
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from test_r4_native_cylinders import _skew

    with experimental_angular_patch(), pytest.raises(GeometryError, match="must be finite"):
        cylinder_cylinder_support(*_skew(), tolerance=10**400)
