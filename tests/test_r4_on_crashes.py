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
