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
    with experimental_angular_patch(), pytest.raises(GeometryError, match="R4 input admission"):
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
    with experimental_angular_patch(), pytest.raises(GeometryError, match="R4 input admission"):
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
            pytest.raises(GeometryError, match="R4 input admission"):
        plane_cylinder_support(plane, cylinder)


def test_an_arc_whose_derivative_overflows_refuses_typed():
    """Same class (Codex r3 probe): radius 1e308 with sweep 2 gave derivative(0) = (0, inf, 0)."""
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e308, 1., 0., 2.)
    with experimental_angular_patch(), np.errstate(all="ignore"), \
            pytest.raises(GeometryError, match="R4 input admission"):
        plane_cylinder_support(plane, cylinder)


def test_an_unrepresentable_cylinder_cylinder_root_witness_refuses_typed():
    """Class sweep (Codex r3 finding 2): a nonparallel pair at 1e308 raised OverflowError in world_witness."""
    from anygeometry.analytic_supports import cylinder_cylinder_support

    first = Cylinder((1e308, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1e308, 1e308)
    second = Cylinder((1e308, 0., -.25e308), (1., 0., 0.), (0., 1., 0.), .5e308, 1e308)
    with experimental_angular_patch(), np.errstate(all="ignore"),             pytest.raises(GeometryError, match="R4 input admission"):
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
    with experimental_angular_patch(), pytest.raises(GeometryError, match="R4 input admission"):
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
            pytest.raises(GeometryError, match="R4 input admission"):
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


# Decision 104: the seven extreme-input tests above (1e308, float max, 2**56, 2**1019 scales) are now refused by the
# shared admission check before their decision-102 site guards; their match names the admission refusal.

# Owner decision 104: one shared admission check at the R4 public entry points (r4_support_events.admit_r4_inputs).
# With an R4 context on, only finite inputs with magnitude <= 2**128, native angles with magnitude <= 2**20 and a
# finite positive tolerance are admitted; anything else is a typed R4SupportRefusal before any decision site.

def test_a_plane_cylinder_start_angle_beyond_the_admitted_range_refuses_at_admission():
    """Codex r5: start 2.**53, sweep 2 published an arc that passed the endpoint check but missed the exact section
    midpoint by about 0.959 (interior angles round to the double grid of spacing 2)."""
    from anygeometry.r4_support_events import R4SupportRefusal
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 2.**53, 2.)
    with experimental_angular_patch(), pytest.raises(R4SupportRefusal, match="admission.*start_angle"):
        plane_cylinder_support(_Z0, cylinder)


def test_a_cap_source_with_angles_beyond_the_admitted_range_refuses_at_admission():
    """Codex r5: r4_generated_event._output_curve with endpoint angles 2**56 and 2**56+2 certified zero error while
    evaluate(0) == evaluate(1). Every public cap entry now admits its source first, so such angles never reach it."""
    from anygeometry.r4_generated_event import axis_normal_source
    from anygeometry.r4_support_events import R4SupportRefusal
    plane = Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.))
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 2.**56, 2.)
    with experimental_angular_patch(), experimental_trim_membership(), \
            pytest.raises(R4SupportRefusal, match="admission.*start_angle"):
        axis_normal_source(plane, cylinder)


@pytest.mark.parametrize("other", ["parallel", "nonparallel"])
def test_a_nan_start_angle_on_the_cylinder_cylinder_routes_refuses_at_admission(other):
    """Codex r5: checksum serialization raised plain ValueError (nan is not JSON compliant) before angle validation
    (r4_parallel_cylinders.py:163, r4_native_cylinders.py:344)."""
    from anygeometry.analytic_supports import cylinder_cylinder_support
    from anygeometry.r4_support_events import R4SupportRefusal
    first = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2., math.nan, 2.)
    second = (Cylinder((.5, 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.) if other == "parallel"
              else Cylinder((-2., 0., 1.), (1., 0., 0.), (0., 1., 0.), .5, 4.))
    with experimental_angular_patch(), pytest.raises(R4SupportRefusal, match="admission.*start_angle"):
        cylinder_cylinder_support(first, second)


@pytest.mark.parametrize("tolerance", [10**400, math.inf], ids=["int_10_400", "inf"])
def test_a_skew_contact_tolerance_beyond_the_admitted_range_refuses_at_admission(tolerance):
    """Codex r5: make_contact with tolerance 10**400 raised OverflowError in float(tolerance) (r4_skew_incidence.py:74)."""
    from anygeometry.r4_skew_incidence import make_contact
    from anygeometry.r4_support_events import R4SupportRefusal
    from test_r4_nonparallel_cylinders import _skew

    with experimental_angular_patch(), experimental_trim_membership():
        model, a, b = _skew(-1.)
        with pytest.raises(R4SupportRefusal, match="admission.*tolerance"):
            make_contact(model, (a, b), tolerance, lambda: None)


@pytest.mark.parametrize("value", [math.nan, math.inf, 2.**129, 10**400, -1e-10],
                         ids=["nan", "inf", "2_129", "int_10_400", "negative"])
def test_the_admission_check_refuses_only_with_an_r4_context_on(value):
    from anygeometry.r4_support_events import R4SupportRefusal, admit_r4_inputs
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1.)
    admit_r4_inputs((cylinder,), value)                     # contexts off: a no-op
    admit_r4_inputs((cylinder,), 2.**128)
    for context in (experimental_angular_patch, experimental_trim_membership):
        with context(), pytest.raises(R4SupportRefusal, match="admission.*tolerance"):
            admit_r4_inputs((cylinder,), value)
        with context():
            admit_r4_inputs((cylinder,), 1e-10)             # the boundary values are admitted
            admit_r4_inputs((cylinder,), 0.)                # zero is decided by the exact routes
            admit_r4_inputs((Cylinder((2.**128, 0., 0.), (0., 0., 1.), (1., 0., 0.), 2.**128, 2.**128,
                                      -2.**20, 2.),), 2.**128)


# Decision 104, Codex review round 1.

@pytest.mark.parametrize("tolerance", ["1e-12", "1/100", True, None], ids=["str", "str_ratio", "bool", "none"])
def test_a_non_numeric_tolerance_refuses_at_admission(tolerance):
    """Fraction() parsed the strings and True was a tolerance of 1: all four published a section."""
    from anygeometry.r4_support_events import R4SupportRefusal
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., 2.)
    with experimental_angular_patch(), pytest.raises(R4SupportRefusal, match="admission.*tolerance"):
        plane_cylinder_support(_Z0, cylinder, tolerance=tolerance)


def test_an_admitted_arc_whose_double_angle_grid_exceeds_the_tolerance_refuses_typed():
    """start 2**20, sweep 2**-32, tolerance 1e-12: evaluate(.25) == evaluate(0) (the double angle grid at 2**20 has
    spacing 2**-32), so the published point set misses the section by about 5.8e-11."""
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 2.**20, 2.**-32)
    with experimental_angular_patch(), pytest.raises(GeometryError, match="positional tolerance"):
        plane_cylinder_support(_Z0, cylinder, tolerance=1e-12)


def test_a_generated_cap_record_on_a_collapsed_double_angle_grid_refuses_typed():
    """_output_curve with exact angles 2**20 and 2**20+2**-33 published a record with evaluate(0) == evaluate(1) and
    reported error 0 (the exact start+sweep was compared, not the double one evaluate() forms)."""
    from types import SimpleNamespace

    from anygeometry.exact_predicates import Box
    from anygeometry.r4_generated_event import _output_curve
    from anygeometry.r4_support_events import R4SupportRefusal

    one, zero = Fraction(1), Fraction(0)
    trim = SimpleNamespace(radius=one, frame=((one, zero, zero), (zero, one, zero), (zero, zero, one)))
    start = Fraction(2**20)
    end = start+Fraction(1, 2**33)
    with pytest.raises(R4SupportRefusal, match="binary record misses"):
        _output_curve(trim, (zero, zero, zero), (Box(start, start), Box(end, end)), (start, end), Fraction(1, 10**12))


# Decision 104, Codex review round 2.

def test_an_admitted_arc_whose_rounded_sweep_product_exceeds_the_tolerance_refuses_typed():
    """R = 2**30, plane z = R*y, start -.75, sweep 1.25, tolerance (R+2)*2**-54: the published arc skipped the exact
    angle .25 + 2**-53 by about 1.01e-7 in z (above 5.96e-8); the grid bound omitted the rounding of sweep*t."""
    big = 2.**30
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., big))
    cylinder = Cylinder((0., 0., -2*big), (0., 0., 1.), (1., 0., 0.), 1., 4*big, -.75, 1.25)
    with experimental_angular_patch(), pytest.raises(GeometryError, match="positional tolerance"):
        plane_cylinder_support(plane, cylinder, tolerance=(big+2)*2.**-54)


def test_a_support_subclass_beyond_the_admitted_range_refuses_at_admission():
    """A Plane subclass with origin 2**129 skipped the exact-type admission and published an ellipse."""
    from anygeometry.r4_support_events import R4SupportRefusal

    class Sub(Plane):
        pass

    plane = Sub((2.**129, 0., 0.), (1., 0., 0.), (0., 1., 0.))
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., 2.)
    with experimental_angular_patch(), pytest.raises(R4SupportRefusal, match="admission.*origin"):
        plane_cylinder_support(plane, cylinder)


# Decision 107 (Codex decision-104 round 2 Mediums).

def _far_start_cylinder_face(kind=Cylinder):
    from anygeometry import GeometryModel
    from anygeometry.entities import OrientedEdge

    model = GeometryModel()
    cylinder = kind((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 2.**21, .5)
    low, high = (model.add_points(tuple(cylinder.evaluate(u, v) for u in (0., .5, 1.))) for v in (0., 1.))
    edges = (model.add_arc(*low), model.add_line(low[-1], high[-1]), model.add_arc(*high), model.add_line(low[0], high[0]))
    uses = tuple(OrientedEdge(e, s) for e, s in zip(edges, (True, True, False, False)))
    return model, model.add_face_from_loop(uses, (0, 1, 2, 3), surface=cylinder)


def test_a_same_face_query_beyond_the_admitted_angle_range_refuses_at_admission():
    """query_intersection(face, face) answered COINCIDENT for a cylindrical face with start 2**21 under either context:
    the same-face shortcut ran before the admission check of the face-pair path."""
    from anygeometry import IntersectionKind, query_intersection

    model, face = _far_start_cylinder_face()
    assert query_intersection(model, face, face).kind is IntersectionKind.COINCIDENT       # contexts off: unchanged
    for context in (experimental_angular_patch, experimental_trim_membership):
        with context():
            result = query_intersection(model, face, face)
        assert result.kind is IntersectionKind.UNCLASSIFIED
        assert result.diagnostics[0] == "r4_support_precondition" and "admission" in result.diagnostics[1]


def test_a_line_cylinder_query_beyond_the_admitted_height_refuses_at_admission():
    """qualified_line_cylinder answered OVERLAP_CURVE for a unit cylinder of height 2**129 under the angular patch."""
    from anygeometry import IntersectionKind
    from anygeometry.predicates import qualified_line_cylinder

    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.**129, -.25, .5)
    assert qualified_line_cylinder((1., 0., 0.), (0., 0., 1.), cylinder).kind is IntersectionKind.OVERLAP_CURVE
    for context in (experimental_angular_patch, experimental_trim_membership):
        with context():
            result = qualified_line_cylinder((1., 0., 0.), (0., 0., 1.), cylinder)
        assert result.kind is IntersectionKind.UNCLASSIFIED and "admission" in result.diagnostics[0]


def test_a_generated_cap_record_reports_its_binary_evaluation_error():
    """_output_curve with exact angles 2**20 and 2**20+2**-33 at tolerance 1e-9 published a record whose two endpoint
    evaluations coincide (evaluate(1) misses the exact end by about 2**-33) and reported error 0."""
    from types import SimpleNamespace

    from anygeometry.exact_predicates import Box
    from anygeometry.r4_generated_event import _output_curve

    one, zero = Fraction(1), Fraction(0)
    trim = SimpleNamespace(radius=one, frame=((one, zero, zero), (zero, one, zero), (zero, zero, one)))
    start = Fraction(2**20)
    end = start+Fraction(1, 2**33)
    arguments = (trim, (zero, zero, zero), (Box(start, start), Box(end, end)), (start, end), Fraction(1, 10**9))
    with experimental_trim_membership():
        curve, error = _output_curve(*arguments)
    assert tuple(curve.evaluate(0.)) == tuple(curve.evaluate(1.))
    assert error >= Fraction(1, 2**34)
    assert _output_curve(*arguments)[1] == 0            # decision 109: both R4 contexts off, the base value


def test_cap_event_validation_refuses_a_curve_error_below_the_binary_evaluation_error():
    """validate_event accepted a cap event whose curve_error omitted the double start+sweep and sweep*t rounding."""
    from dataclasses import replace as dc_replace

    from anygeometry.r4_generated_event import _coefficients, _output_error, _published_error, validate_event
    from anygeometry.r4_support_events import R4SupportRefusal
    from test_r4_generated_event import clipping, model_pair

    with experimental_angular_patch(), experimental_trim_membership():
        (curve, event), domain = clipping(*model_pair())
        trim = domain._r4_trim_certificate()
        center = tuple(o+event.height*a for o, a in zip(trim.origin, trim.frame[2], strict=True))
        vectors = _coefficients(trim, center)
        understated = _output_error(vectors, event.angles, curve)
        assert understated < _published_error(vectors, event.angles, curve) <= event.curve_error
        validate_event(event, trim, curve, 1e-8, lambda: None)
        for candidate in (event, event.reversed()):
            validate_event(candidate, trim, candidate.curve, 1e-8, lambda: None)
        with pytest.raises(R4SupportRefusal, match="output witness"):
            validate_event(dc_replace(event, curve_error=understated), trim, curve, 1e-8, lambda: None)


# Decision 107, Codex review round 1.

def test_queries_on_a_far_start_cylinder_subclass_or_with_a_distant_edge_refuse_at_admission():
    """A Cylinder subclass skipped the exact-type admission of the same-face shortcut (COINCIDENT), and a spline far
    from the face returned DISJOINT from the bounds shortcut before the face's 2**21 start angle was checked."""
    from anygeometry import IntersectionKind, query_intersection

    class Sub(Cylinder):
        pass

    sub_model, sub_face = _far_start_cylinder_face(Sub)
    model, face = _far_start_cylinder_face()
    a, b, c = model.add_points(((20., 0., .5), (21., 1., .5), (22., 0., .5)))
    edge = model.handle("edge", model.add_spline(a, (b,), c))
    assert query_intersection(sub_model, sub_face, sub_face).kind is IntersectionKind.COINCIDENT    # contexts off
    assert query_intersection(model, edge, face).kind is IntersectionKind.DISJOINT
    for context in (experimental_angular_patch, experimental_trim_membership):
        with context():
            results = (query_intersection(sub_model, sub_face, sub_face), query_intersection(model, edge, face),
                       query_intersection(model, face, edge))
        for result in results:
            assert result.kind is IntersectionKind.UNCLASSIFIED
            assert result.diagnostics[0] == "r4_support_precondition" and "admission" in result.diagnostics[1]


# Decision 109: the honest cap curve_error is gated to an R4 context.

def test_an_r3_only_cap_plan_is_bit_identical_to_the_base(monkeypatch):
    """With only R3 source stations on (both R4 contexts off) the model_pair() cap error rose from 6.12e-16 to
    3.94e-15 and the plan checksum changed (decision 107 at 00c946d). Base 723ddf0 values, model id fixed."""
    from uuid import UUID

    import anygeometry.model as model_module
    from anygeometry import plan_intersections
    from anygeometry.r3_source_stations import experimental_source_station_identity
    from test_r4_generated_event import model_pair

    monkeypatch.setattr(model_module, "uuid4", lambda: UUID(int=107))
    model, plate, side = model_pair()
    with experimental_source_station_identity():
        plan = plan_intersections(model, (plate, side), policy="connect")
    errors = [path.cap_source.curve_error for arrangement in plan.arrangements for path in arrangement.paths
              if getattr(path, "cap_source", None) is not None]
    assert errors == [Fraction(185064175, 302231454903657293676544)]*2
    # Design section 13: the plan's one reversed rim arc binds the arc it reads backwards (``reversal_of``, which the
    # F1-F3 readers decide on). Every stored value is main's (64a89eb: 72168df1389e...), which the checksum without
    # that field reproduces.
    assert plan.content_checksum == "17dc9de93e5220917e222a62d6fe09d49b9c1b46625f37fbb351e5dacee1d8d3"
