"""Scoped A2/A4 experimental coordinate predicates, including refusal parity."""
from fractions import Fraction
from math import inf, nextafter, tau

import pytest

from anygeometry.analytic_supports import _inside, cylinder_cylinder_support
from anygeometry.exact_predicates import Canonical, DegenerateWithinBound, certified_compare
from anygeometry.quadric_supports import _inside_patch, _inside_patch_many
from anygeometry.r4_angular_patch import (
    AngularPatchRefusal, angular_patch_enabled, experimental_angular_patch, lifted_patch_phase,
)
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


def test_ambiguous_nonzero_boundary_has_identical_refusals():
    surface, point = cylinder(start=1e-300), (1., 0., 1.)
    with experimental_angular_patch():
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
def test_default_sweep_preserves_its_exact_gap_until_tolerance_covers_it(direction):
    surface = cylinder(sweep=direction*tau)
    gap = (1.,-direction*2.**-53,1.)
    covered = (1.,-direction*2.**-51,1.)
    with experimental_angular_patch():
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
    surface = Cylinder((0,0,0), (1,1,0), (0,0,1), 1., 1., 0., 1.)
    with experimental_angular_patch(), pytest.raises(AngularPatchRefusal, match="uncertified_stored_frame"):
        _inside_patch(surface, (100.,100.,4.), 0.)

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
