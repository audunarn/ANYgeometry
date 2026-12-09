"""A2/A4 support admission and refusal parity on the native routes."""
from contextlib import nullcontext
from fractions import Fraction
from math import inf, nextafter, tau

import numpy as np
import pytest

from anygeometry.analytic_supports import _inside, cylinder_cylinder_support
from anygeometry.exact_predicates import Canonical, DegenerateWithinBound, certified_compare
from anygeometry.predicates import IntersectionKind, qualified_line_cylinder
from anygeometry.quadric_supports import _inside_patch, _inside_patch_many, cone_support
from anygeometry.r4_angular_patch import (
    AngularPatchRefusal, angular_patch_enabled, both_patch_candidates, experimental_angular_patch, lifted_patch_phase,
    patch_frame_coordinates, support_patch_coordinates,
)
from anygeometry.r4_support_events import R4SupportRefusal
from anygeometry.surfaces import Cone, Cylinder


def cylinder(start=0., sweep=1., height=2., origin=(0, 0, 0)):
    return Cylinder(origin, (0, 0, 1), (1, 0, 0), 1., height, start, sweep)


def decisions(surface, point, tol):
    values = [_inside_patch(surface, point, tol), _inside_patch_many(surface, [point], tol)[0]]
    if isinstance(surface, Cylinder):
        values.append(_inside(surface, point, tol))
    return tuple(map(bool, values))


@pytest.mark.parametrize(("start", "sweep", "point", "inside"), (
    (0., 1., (1., 0., 0.), True),               # exact authored start ray and cap
    (1., -1., (1., 0., 2.), True),              # same region, opposite turn
    (0., 1., (1., -0.05, 1.), False),           # before start, no slack
    (3., .5, (-1., 0., 1.), True),              # chart crosses the atan2 cut
    (3.5, -.5, (-1., 0., 1.), True),
    (0., 4., (-1., 0., 1.), True),              # larger-than-pi sector
    (0., 4., (0., -1., 1.), False),
))
def test_partial_patch(start, sweep, point, inside):
    with experimental_angular_patch():
        assert decisions(cylinder(start, sweep), point, 0.) == (inside,)*3


def test_slack_both_angular_ends_and_reversed_axial_equality():
    surface = cylinder(height=-2.)
    with experimental_angular_patch():
        assert decisions(surface, (1., -.05, -2.125), .125) == (True,)*3
        assert decisions(surface, (1., -.05, -2.25), .125) == (False,)*3
        # atan2(1, 0.5) lies between 1 and 1.125.
        assert decisions(surface, (.5, 1., 0.), .125) == (True,)*3
        assert decisions(surface, (.5, 1., 0.), 0.) == (False,)*3


def test_vector_mixed_scalars_preserve_exact_coordinate_before_subtraction():
    origin_x = 1 << 53
    with experimental_angular_patch():
        surface = cylinder(origin=(origin_x, 0., 0.))
        assert decisions(surface, (origin_x+1, 0., 1.), 0.) == (True,)*3


def test_coordinate_lift_uses_supplied_reference_and_refuses_antipodal_tie():
    surface = cylinder(start=3., sweep=0.5)
    engine = Canonical(0)
    phase = lifted_patch_phase(engine, surface, (-1,0,1), 3)
    pi = engine.pi()
    assert phase.lo <= pi.hi and phase.hi >= pi.lo
    assert 3 < phase.lo <= phase.hi < 3.15
    with pytest.raises(DegenerateWithinBound):
        certified_compare("test.cut", lambda e: lifted_patch_phase(e, surface, (-1,0,1), 0), 0)


def test_cone_uses_max_end_radius_and_positive_radius():
    surface = Cone((0,0,0), (0,0,1), (1,0,0), 0., 2., 2., 0., 1.)
    with experimental_angular_patch():
        assert decisions(surface, (1., -.07, 1.), .125) == (False, False)
        tiny = Fraction(1, 1 << 300)
        assert decisions(surface, (tiny, 0, tiny), 0.) == (True, True)
        for point, reason in (((0,0,0), "azimuth_at_axis"), ((1,0,0), "nonpositive_cone_radius")):
            for call in (lambda: _inside_patch(surface, point, 0.),
                         lambda: _inside_patch_many(surface, [point], 0.)):
                with pytest.raises(AngularPatchRefusal) as exc:
                    call()
                assert exc.value.reason == reason


@pytest.mark.parametrize("context", (nullcontext, experimental_angular_patch))
def test_ambiguous_nonzero_boundary_has_identical_refusals(context):
    surface, point = cylinder(start=1e-300), (1., 0., 1.)
    with context():
        failures = []
        for call in (lambda: _inside(surface, point, 0.), lambda: _inside_patch(surface, point, 0.),
                     lambda: _inside_patch_many(surface, [point], 0.)):
            with pytest.raises(DegenerateWithinBound) as exc:
                call()
            failures.append((exc.value.predicate, exc.value.entities, exc.value.enclosure))
        assert failures[0] == failures[1] == failures[2]


def test_default_sweep_keeps_the_inclusive_zero_seam_and_restores_context():
    surface = cylinder(sweep=tau)
    assert _inside(surface, (1.,0.,1.), 0.)
    with experimental_angular_patch():
        with experimental_angular_patch():
            assert angular_patch_enabled()
        assert decisions(surface,(1.,0.,1.),0.) == (True,True,True)
    assert not angular_patch_enabled()
    assert _inside(surface, (1.,0.,1.), 0.)


@pytest.mark.parametrize("direction",[1,-1])
@pytest.mark.parametrize("context", (nullcontext, experimental_angular_patch))
def test_default_sweep_preserves_its_exact_gap_until_tolerance_covers_it(direction, context):
    surface = cylinder(sweep=direction*tau)
    gap = (1.,-direction*2.**-53,1.)
    covered = (1.,-direction*2.**-51,1.)
    with context():
        assert decisions(surface,gap,0.) == (False,False,False)
        assert decisions(surface,covered,0.) == (True,True,True)
        assert decisions(surface,gap,1e-10) == (True,True,True)


def test_public_parallel_pair_does_not_drop_refusing_patch_on_reversal():
    partial = cylinder(start=2., sweep=0.1)
    full = cylinder(sweep=nextafter(tau,inf), origin=(1.,0.,0.))
    with experimental_angular_patch():
        for pair in ((partial, full), (full, partial)):
            with pytest.raises(AngularPatchRefusal) as exc:
                cylinder_cylinder_support(*pair)
            assert exc.value.reason == "unbound_full_or_multiple_turn"


def test_unbound_frame_refuses_before_axial_exclusion():
    surface = Cylinder((0,0,0), (1,1,0), (1,1,1.e-15), 1., 1., 0., 1.)
    with experimental_angular_patch(), pytest.raises(AngularPatchRefusal, match="uncertified_stored_frame"):
        _inside_patch(surface, (100.,100.,4.), 0.)


@pytest.mark.parametrize("support", (Cylinder, Cone))
@pytest.mark.parametrize("case", ("frame", "period", "axis"))
def test_default_scalar_and_batch_refuse_uncertified_support(support, case):
    assert not angular_patch_enabled()
    axis, radial = ((1,1,0), (1,1,1.e-15)) if case == "frame" else ((0,0,1), (1,0,0))
    sweep = nextafter(tau, inf) if case == "period" else 1.
    radii = (1.,) if support is Cylinder else (1., 2.)
    surface = support((0,0,0), axis, radial, *radii, 2., 0., sweep)
    point = (0.,0.,1.) if case == "axis" else (1.,0.,1.)
    reason = {"frame":"uncertified_stored_frame", "period":"unbound_full_or_multiple_turn",
              "axis":"azimuth_at_axis"}[case]
    for classify in (
        lambda: _inside_patch(surface, point, 0.),
        lambda: _inside_patch_many(surface, [(1.,0.,-1.), point], 0.),
    ):
        with pytest.raises(AngularPatchRefusal, match=reason):
            classify()


def test_default_both_patches_preserve_refusal_after_one_excludes():
    rejected = cylinder(start=2., sweep=.1)
    unproved = cylinder(sweep=nextafter(tau, inf))
    for pair in ((rejected, unproved), (unproved, rejected)):
        with pytest.raises(AngularPatchRefusal, match="unbound_full_or_multiple_turn"):
            both_patch_candidates(_inside_patch, *pair, (1.,0.,1.), 0.)


@pytest.mark.parametrize("support", (Cylinder, Cone))
def test_rotated_patch_inverts_the_stored_evaluation_frame(support):
    radii = (1.,) if support is Cylinder else (1., 2.)
    surface = support((2,4,8), (1,2,3), (1,-4,3), *radii, 2., 0., 1.)
    frame = surface.radial_direction, surface.circumferential_direction, surface.axis

    def world(x, y, z):
        return tuple(Fraction(o) + sum(c*Fraction(a) for c, a in zip((x,y,z), column, strict=True))
                     for o, column in zip(surface.origin, zip(*frame, strict=True), strict=True))

    tiny = Fraction(1, 2**90)
    for y, z, inside in ((tiny, 1, True), (-tiny, 1, False), (0, 2, True), (0, 2+tiny, False)):
        point = world(1, y, z)
        assert support_patch_coordinates(surface, point) == (1, y, z)
        assert all(value is inside for value in decisions(surface, point, 0.))
    with pytest.raises(AngularPatchRefusal, match="uncertified_stored_frame"):
        patch_frame_coordinates(surface, world(1, 0, 0))


@pytest.mark.parametrize("bad_cross", ((0,-1,0), (0,1), (0,1,float("nan"))))
def test_default_angular_patch_refuses_an_inconsistent_stored_cross_product(bad_cross):
    surface = cylinder()
    object.__setattr__(surface, "_circumferential", np.asarray(bad_cross))
    with pytest.raises(AngularPatchRefusal, match="uncertified_stored_frame"):
        _inside_patch_many(surface, [(1.,0.,1.)], 0.)
    result = qualified_line_cylinder((-2.,0.,1.), (1.,0.,0.), surface)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert not result.components
    assert "uncertified_stored_frame" in result.diagnostics[0]


def test_default_qualified_cylinder_refuses_uncertified_patch():
    surface = cylinder(sweep=nextafter(tau, inf))
    result = qualified_line_cylinder((-2.,0.,1.), (1.,0.,0.), surface)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert not result.components
    assert "unbound_full_or_multiple_turn" in result.diagnostics[0]
    unbounded = qualified_line_cylinder((-2.,0.,1.), (1.,0.,0.), surface, bounded=False)
    assert unbounded.kind is IntersectionKind.CROSS


def test_default_coaxial_ring_only_uses_the_common_angular_patch():
    cone = Cone((0,0,0), (0,0,1), (1,0,0), .5, 1.5, 2., 0., 1.)
    disjoint = cylinder(start=2., sweep=.5)
    partial = cylinder(start=.5, sweep=1.)
    for pair in ((cone, disjoint), (disjoint, cone)):
        result = cone_support(*pair)
        assert not (result.curves or result.points or result.segments or result.coincident)
    for pair in ((cone, partial), (partial, cone)):
        arc, = cone_support(*pair).curves
        assert (arc.start_angle, arc.sweep_angle) == (.5, .5)


@pytest.mark.parametrize("sign", (-1, 1))
def test_default_rotated_coaxial_ring_uses_the_shared_affine_frame(sign):
    axis, radial = (1,2,3), (1,-4,3)
    cone = Cone((0,0,0), axis, radial, .5, 1.5, 2., 0., 1.)
    other = Cylinder(cone.axis/2, tuple(sign*a for a in axis), radial, 1., sign*2., sign*.5, sign*1.)
    for pair in ((cone, other), (other, cone)):
        arc, = cone_support(*pair).curves
        assert (arc.start_angle, arc.sweep_angle) == (.5, .5)
        for t in (0., .5, 1.):
            assert arc.evaluate(t) == pytest.approx(cone.evaluate(.5+.5*t, .5), abs=2.e-15)


def test_rotated_coaxial_ring_refuses_separately_rounded_incompatible_charts():
    axis = (1,2,3)
    cone = Cone((0,0,0), axis, (1,-4,3), .5, 1.5, 2., 0., 1.)
    cylinder = Cylinder((0,0,0), axis, (3,0,-1), 1., 2., 0., 1.)
    with pytest.raises(R4SupportRefusal, match="exact common affine frame"):
        cone_support(cone, cylinder)


def test_uncertified_frame_refuses_before_trim_inversion(monkeypatch):
    from anygeometry import GeometryModel
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.entities import OrientedEdge
    from anygeometry.material_arrangement import MaterialDomain

    support = Cylinder((0, 0, 0), (1, 1, 0), (0, 0, 1), 1, 1, 0, 1)
    model = GeometryModel()
    bottom, top = [model.add_points([support.evaluate(u, v) for u in (0, .5, 1)])
                   for v in (0, 1)]
    paths = [(model.add_arc(*bottom), True), (model.add_line(bottom[2], top[2]), True),
             (model.add_arc(*top), False), (model.add_line(bottom[0], top[0]), False)]
    fid = model.add_face_from_loop(tuple(OrientedEdge(e,f) for e,f in paths), surface=support)
    p = tuple(support.evaluate(0, .5))
    domain = MaterialDomain.from_model(model, fid)
    uv = model.face_local_uv(fid, p)
    assert model.face_contains_uv(fid, uv)
    def unexpected(*args):
        pytest.fail("an uncertified-frame decision reached sampled trim inversion")
    monkeypatch.setattr(MaterialDomain, "uv", unexpected)
    monkeypatch.setattr(model, "face_trim_loops_uv", unexpected)
    with experimental_angular_patch():
        for check in (lambda: domain.contains(LinePath(p,p), 0., 1e-9),
                      lambda: domain.contains(LinePath(p,p), 0., 1e-9, boundary=False),
                      lambda: model.face_contains_uv(fid, uv),
                      lambda: model.project_to_face(fid, p),
                      lambda: model.project_to_face_many(fid, [p], initial_uv=[uv])):
            with pytest.raises(AngularPatchRefusal) as refusal:
                check()
            assert refusal.value.reason == 'uncertified_stored_frame'
            assert refusal.value.entities == (fid,)



@pytest.mark.parametrize("height_sign", [-1,1])
def test_axial_exclusion_precedes_undefined_native_azimuth(height_sign):
    cone = Cone((0,0,0),(0,0,1),(1,0,0),0.,2.,height_sign*2.,0.,1.)
    with experimental_angular_patch():
        assert decisions(cone,(1.,0.,-height_sign),0.) == (False,False)
        assert decisions(cone,(0.,0.,-height_sign),0.) == (False,False)
        with pytest.raises(AngularPatchRefusal,match="nonpositive_cone_radius"):
            decisions(cone,(1.,0.,0.),0.)
