"""Decision 157 (L18 S2a): a plane meeting a polynomial patch at an angle along one shared edge."""
from fractions import Fraction as Q

import pytest

from anygeometry._local_curvature import LocalApproximationNotCertified
from anygeometry._local_joint_wedge import (JOINT_WEDGE, JOINT_WEDGE_ACKNOWLEDGEMENT, JointWedge,
                                            experimental_joint_wedge, joint_wedge_enabled, plane_patch_wedges)
from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.surfaces import Plane

ARCH = ((.5, .5, 0.), (1.5, 1.5, 0.), (2.5, .5, 0.))
STRAIGHT = ((0., 0., 0.), (1., 0., 0.), (2., 0., 0.))
GROUND = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))


def lifted(rim, vector):
    return tuple(tuple(x+d for x, d in zip(p, vector)) for p in rim)


def patch(rows, weights=None, *, degree_v=None, knots_u=None, knots_v=None):
    """A Bezier patch from rows over u, each a column of points over v."""
    m, n = len(rows)-1, len(rows[0])-1
    return NurbsSurface(m, n, knots_u or (0.,)*(m+1)+(1.,)*(m+1), knots_v or (0.,)*(n+1)+(1.,)*(n+1),
                        tuple(tuple(column) for column in rows), weights)


def wall(rim, vector, weights=None):
    return patch(tuple((p, q) for p, q in zip(rim, lifted(rim, vector))), weights)


def on(surface, start, end):
    """A boundary chart curve of ``surface`` from chart point ``start`` to ``end``."""
    return CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (start, end)))


def wedges(A, rim_A, rim_B, *, plane=GROUND, edges=(5, 5), order=(1, 2), exclude=frozenset()):
    loops = {1: (((rim_A, edges[0]),),), 2: (((rim_B, edges[1]),),)}
    supports = {1: A, 2: plane}
    return plane_patch_wedges({f: supports[f] for f in order}, {f: loops[f] for f in order},
                              check=lambda: None, exclude=exclude)


def slope(result):
    assert set(result) == {frozenset((1, 2))}
    cert = result[frozenset((1, 2))]
    assert (cert.patch_face, cert.plane_face, cert.edge) == (1, 2, 5)
    return cert.slope_lower


def assert_slope(value, exact_square):
    assert 0 < value and value*value <= exact_square < (value+Q(1, 1 << 50))**2


# --- the certificate itself -----------------------------------------------------------------

def test_vertical_wall_on_an_arch_has_slope_one():
    A = wall(ARCH, (0., 0., 1.))
    assert slope(wedges(A, on(A, (0., 0.), (1., 0.)), BezierPath(ARCH[::-1]))) == 1


@pytest.mark.parametrize('vector', [(0., 1., 1.), (0., -1., 1.), (0., 1., -1.)])
def test_wall_leaning_at_45_degrees_has_slope_sin_45(vector):
    A = wall(STRAIGHT, vector)
    assert_slope(slope(wedges(A, on(A, (0., 0.), (1., 0.)), BezierPath(STRAIGHT))), Q(1, 2))


def test_both_orientations_either_face_order_and_any_rim_side():
    down = wall(ARCH, (0., 0., -1.))
    assert slope(wedges(down, BezierPath(ARCH), BezierPath(ARCH), order=(2, 1))) == 1
    up = wall(ARCH, (0., 0., 1.))
    # The rim as the v = 1 row, the u = 0 column and the u = 1 column of the net.
    flipped = patch(tuple((q, p) for p, q in up.controls))
    assert slope(wedges(flipped, on(flipped, (1., 1.), (0., 1.)), BezierPath(ARCH))) == 1
    columns = patch((ARCH, lifted(ARCH, (0., 0., 1.))))
    assert slope(wedges(columns, on(columns, (0., 0.), (0., 1.)), BezierPath(ARCH))) == 1
    last = patch((lifted(ARCH, (0., 0., 1.)), ARCH))
    assert slope(wedges(last, on(last, (1., 1.), (1., 0.)), BezierPath(ARCH[::-1]))) == 1


@pytest.mark.parametrize('scale,offset', [(1e3, (0., 0., 0.)), (1e-3, (0., 0., 0.)),
                                          (1., (1e6, -2e6, 3e6)), (1e3, (1e6, 1e6, -1e6))])
def test_large_offsets_and_scaled_units_keep_the_slope(scale, offset):
    rim = tuple(tuple(scale*x+o for x, o in zip(p, offset)) for p in STRAIGHT)
    plane = Plane(offset, (1., 0., 0.), (0., 1., 0.))
    A = wall(rim, (0., scale, scale))
    assert_slope(slope(wedges(A, on(A, (0., 0.), (1., 0.)), BezierPath(rim), plane=plane)), Q(1, 2))


def test_constant_rational_weights_are_a_polynomial_patch():
    A = wall(ARCH, (0., 0., 1.), weights=((2., 2.),)*3)
    assert slope(wedges(A, on(A, (0., 0.), (1., 0.)), BezierPath(ARCH))) == 1


@pytest.mark.parametrize('weights', [((1., 1.), (1., 1.0000000000000002), (1., 1.)),
                                     ((1., 1.), (.5, .5), (1., 1.)), ((3., 3.), (3., 3.), (3., 3.0000000000000004))])
def test_weights_that_only_look_constant_are_refused(weights):
    A = wall(ARCH, (0., 0., 1.), weights=weights)
    assert wedges(A, BezierPath(ARCH), BezierPath(ARCH)) == {}


def mixed_patch():
    # g(u) has Bernstein coefficients (1, -1/2, 1): positive (minimum 1/4 at u = 1/2), but only
    # subdivision shows it.
    return patch(tuple((p, (p[0], 0., z)) for p, z in zip(STRAIGHT, (1., -.5, 1.))))


def test_positive_g_with_mixed_coefficients_is_admitted_after_subdivision():
    A = mixed_patch()
    assert slope(wedges(A, BezierPath(STRAIGHT), BezierPath(STRAIGHT))) == Q(1, 4)


def test_wedge_subdivision_is_charged_to_the_active_qualification_budget():
    from anygeometry.plane_nurbs import CURRENT_WORK, PlaneNurbsNotCertified
    from anygeometry.section_audit import Work
    work = Work(100, 32)
    token = CURRENT_WORK.set(work)
    try:
        assert slope(wedges(mixed_patch(), BezierPath(STRAIGHT), BezierPath(STRAIGHT))) == Q(1, 4)
    finally:
        CURRENT_WORK.reset(token)
    assert work.boxes == 3 and work.subdivisions == 1
    token = CURRENT_WORK.set(Work(2, 32))
    try:
        with pytest.raises(PlaneNurbsNotCertified):
            wedges(mixed_patch(), BezierPath(STRAIGHT), BezierPath(STRAIGHT))
    finally:
        CURRENT_WORK.reset(token)
    # A depth cap of 1 is enough for the one split this patch needs.
    token = CURRENT_WORK.set(Work(100, 1))
    try:
        assert slope(wedges(mixed_patch(), BezierPath(STRAIGHT), BezierPath(STRAIGHT))) == Q(1, 4)
    finally:
        CURRENT_WORK.reset(token)


def test_active_depth_cap_that_leaves_g_unresolved_is_a_typed_refusal():
    from anygeometry.plane_nurbs import CURRENT_WORK, PlaneNurbsNotCertified
    from anygeometry.section_audit import Work
    token = CURRENT_WORK.set(Work(100, 0))
    try:
        with pytest.raises(PlaneNurbsNotCertified, match='active depth cap 0'):
            wedges(mixed_patch(), BezierPath(STRAIGHT), BezierPath(STRAIGHT))
    finally:
        CURRENT_WORK.reset(token)
    # A cap no tighter than the helper's own depth limit is not the budget's refusal: a
    # tangent joint stays an ordinary non-admission.
    heights = (Q(1), Q(-1), Q(1))   # tangent at one interior point of the edge only
    A = patch(tuple((p, (p[0], p[1], float(z))) for p, z in zip(STRAIGHT, heights)))
    token = CURRENT_WORK.set(Work(10_000, 32))
    try:
        assert wedges(A, BezierPath(STRAIGHT), BezierPath(STRAIGHT)) == {}
    finally:
        CURRENT_WORK.reset(token)


def test_proven_sign_change_is_a_non_admission_even_under_a_zero_depth_cap():
    from anygeometry.plane_nurbs import CURRENT_WORK
    from anygeometry.section_audit import Work
    heights = (Q(1), Q(0), Q(-1))   # g(u, 0) = 1 - 2u: the wall crosses the plane at u = 1/2
    A = patch(tuple((p, (p[0], p[1], float(z))) for p, z in zip(STRAIGHT, heights)))
    assert wedges(A, BezierPath(STRAIGHT), BezierPath(STRAIGHT)) == {}
    token = CURRENT_WORK.set(Work(100, 0))
    try:
        assert wedges(A, BezierPath(STRAIGHT), BezierPath(STRAIGHT)) == {}
    finally:
        CURRENT_WORK.reset(token)


def test_a_frozen_caller_exception_reaches_the_caller_unchanged(monkeypatch):
    # Codex round 5: restoring the context through the exception's own __setattr__ replaced a
    # frozen exception with FrozenInstanceError. (Decision 162: when the helper runs inside an
    # outer handler, Python may set the carried error's __context__; that is accepted.)
    import dataclasses
    import anygeometry._local_joint_wedge as module

    @dataclasses.dataclass(frozen=True)
    class Frozen(LocalApproximationNotCertified):
        code: str = 'frozen'
    monkeypatch.setattr(module, '_CHECK_PERIOD', 1)
    error, calls = Frozen(), []

    def check():
        calls.append(1)
        if len(calls) == 3:   # the first check made from inside the subdivision
            raise error
    with pytest.raises(Frozen) as raised:
        plane_patch_wedges({1: mixed_patch(), 2: GROUND}, {1: (((BezierPath(STRAIGHT), 5),),),
                           2: (((BezierPath(STRAIGHT), 5),),)}, check=check)
    assert raised.value is error


def test_work_guard_refusal_while_charging_a_split_is_not_swallowed():
    from anygeometry.errors import GeometryError
    from anygeometry.plane_nurbs import CURRENT_WORK

    class GuardedWork:
        max_boxes, max_depth, boxes = 100, 32, 0

        def take(self):
            self.boxes += 1
            return True

        @property
        def subdivisions(self):
            return 0

        @subdivisions.setter
        def subdivisions(self, value):
            raise GeometryError('work counters changed')
    token = CURRENT_WORK.set(GuardedWork())
    try:
        with pytest.raises(GeometryError, match='work counters changed'):
            wedges(mixed_patch(), BezierPath(STRAIGHT), BezierPath(STRAIGHT))
    finally:
        CURRENT_WORK.reset(token)


def test_a_refusal_raised_from_inside_the_wedge_keeps_its_own_cause(monkeypatch):
    import anygeometry._local_joint_wedge as module
    monkeypatch.setattr(module, '_CHECK_PERIOD', 1)
    root = ValueError('root cause')
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 3:
            raise LocalApproximationNotCertified('cancelled') from root
    with pytest.raises(LocalApproximationNotCertified, match='cancelled') as raised:
        plane_patch_wedges({1: mixed_patch(), 2: GROUND}, {1: (((BezierPath(STRAIGHT), 5),),),
                           2: (((BezierPath(STRAIGHT), 5),),)}, check=check)
    assert raised.value.__cause__ is root


def test_cancellation_inside_subdivision_is_a_refusal_not_a_non_admission(monkeypatch):
    import anygeometry._local_joint_wedge as module
    monkeypatch.setattr(module, '_CHECK_PERIOD', 1)
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 3:   # the first check made from inside the subdivision
            raise LocalApproximationNotCertified('cancelled')
    with pytest.raises(LocalApproximationNotCertified, match='cancelled'):
        plane_patch_wedges({1: mixed_patch(), 2: GROUND}, {1: (((BezierPath(STRAIGHT), 5),),),
                           2: (((BezierPath(STRAIGHT), 5),),)}, check=check)


def test_reach_must_stay_strictly_inside_the_edge_clearance():
    from anygeometry._local_joint_wedge import WedgeCertificate, finish_joint_wedges
    cert = {frozenset((1, 2)): WedgeCertificate(1, 2, 5, Q(1))}
    limits = {1: Q(1, 64), 2: Q(1, 64)}   # band 1/32, reach 1/16
    record = finish_joint_wedges(cert, limits, {5: Q(1, 16)+Q(1, 1 << 40)})[frozenset((1, 2))]
    assert (record.band_upper, record.reach_upper) == (Q(1, 32), Q(1, 16))
    assert record.acknowledgement == JOINT_WEDGE_ACKNOWLEDGEMENT
    for clearance in ({5: Q(1, 16)}, {5: Q(1, 32)}, {}):
        with pytest.raises(LocalApproximationNotCertified, match='joint wedge reach is not below'):
            finish_joint_wedges(cert, limits, clearance)


def test_reversed_transformed_rim_occurrence_must_match_the_patch_exactly():
    base = wall(ARCH, (0., 0., 1.))
    moved = wall(lifted(ARCH, (1., 0., 0.)), (0., 0., 1.))
    shift = ((1., 0., 0., 1.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    rim = CurveOnSurface(base, NurbsCurve(1, (0., 0., 1., 1.), ((1., 0.), (0., 0.))), transform=shift)
    world = lifted(ARCH, (1., 0., 0.))
    assert slope(wedges(moved, rim, BezierPath(world))) == 1
    # One ULP off in the transform: the occurrence is no longer the patch's rim.
    import math
    ulp = ((1., 0., 0., math.nextafter(1., 2.)),)+shift[1:]
    rim = CurveOnSurface(base, NurbsCurve(1, (0., 0., 1., 1.), ((1., 0.), (0., 0.))), transform=ulp)
    assert wedges(moved, rim, BezierPath(world)) == {}


def test_tangent_joint_is_refused():
    # h = v^2: the wall leaves the plane tangentially along the whole edge.
    A = patch(tuple((p, (p[0], p[1]-.5, 0.), (p[0], p[1]-1., 1.)) for p in ARCH))
    assert wedges(A, BezierPath(ARCH), BezierPath(ARCH)) == {}
    # Tangent at one interior point of the edge only.
    heights = (Q(1), Q(-1), Q(1))   # g(u, 0) = (1 - 2u)^2 touches 0 at u = 1/2
    A = patch(tuple((p, (p[0], p[1], float(z))) for p, z in zip(STRAIGHT, heights)))
    assert wedges(A, BezierPath(STRAIGHT), BezierPath(STRAIGHT)) == {}


def test_wall_that_dips_back_to_the_plane_is_refused():
    A = patch(tuple((p, (p[0], p[1]-.5, 1.), (p[0], p[1]-1., 0.)) for p in ARCH))
    assert wedges(A, BezierPath(ARCH), BezierPath(ARCH)) == {}
    # It also dips below the plane.
    A = patch(tuple((p, (p[0], p[1]-.5, 1.), (p[0], p[1]-1., -.1)) for p in ARCH))
    assert wedges(A, BezierPath(ARCH), BezierPath(ARCH)) == {}


def test_patch_side_edge_meeting_the_plane_elsewhere_is_refused():
    # The u = 1 side bends back and reaches the plane at its top corner.
    rows = ((STRAIGHT[0], (0., 0., 1.), (0., 0., 2.)), (STRAIGHT[1], (1., 0., 1.), (1., 0., 2.)),
            (STRAIGHT[2], (2., 0., 2.), (3., 0., 0.)))
    A = patch(rows)
    assert wedges(A, BezierPath(STRAIGHT), BezierPath(STRAIGHT)) == {}


def test_rim_that_is_an_interior_iso_curve_is_refused():
    # The wall runs from z = -1 to z = 1; the shared curve is its v = 1/2 iso-curve.
    A = wall(lifted(STRAIGHT, (0., 0., -1.)), (0., 0., 2.))
    assert wedges(A, BezierPath(STRAIGHT), BezierPath(STRAIGHT)) == {}


def test_rim_not_exactly_on_the_plane_is_refused():
    rim = lifted(STRAIGHT, (0., 0., 2.**-40))
    A = wall(rim, (0., 0., 1.))
    assert wedges(A, BezierPath(rim), BezierPath(rim)) == {}


def test_same_geometry_with_a_different_edge_id_is_refused():
    A = wall(ARCH, (0., 0., 1.))
    assert wedges(A, BezierPath(ARCH), BezierPath(ARCH), edges=(5, 15)) == {}


def test_occurrences_that_are_not_one_net_are_refused():
    A = wall(ARCH, (0., 0., 1.))
    other = ((.5, .5, 0.), (1.5, 1.25, 0.), (2.5, .5, 0.))
    assert wedges(A, BezierPath(ARCH), BezierPath(other)) == {}
    # The patch's own rim differs from the shared occurrence (wrong support for the curve).
    assert wedges(wall(other, (0., 0., 1.)), BezierPath(ARCH), BezierPath(ARCH)) == {}


def test_out_of_scope_pairs_are_refused():
    A = wall(ARCH, (0., 0., 1.))
    # Several shared edges, or one edge used twice by a face.
    loops = {1: (((BezierPath(ARCH), 5), (LinePath((2.5, .5, 0.), (.5, .5, 0.)), 6)),),
             2: (((BezierPath(ARCH), 5), (LinePath((2.5, .5, 0.), (.5, .5, 0.)), 6)),)}
    assert plane_patch_wedges({1: A, 2: GROUND}, loops, check=lambda: None) == {}
    twice = {1: (((BezierPath(ARCH), 5),), ((BezierPath(ARCH), 5),)), 2: (((BezierPath(ARCH), 5),),)}
    assert plane_patch_wedges({1: A, 2: GROUND}, twice, check=lambda: None) == {}
    # Curved against curved (S2b), and a multi-span patch.
    B = wall(ARCH, (0., 0., -1.))
    loops = {1: (((BezierPath(ARCH), 5),),), 2: (((BezierPath(ARCH), 5),),)}
    assert plane_patch_wedges({1: A, 2: B}, loops, check=lambda: None) == {}
    spans = NurbsSurface(2, 1, (0., 0., 0., .5, 1., 1., 1.), (0., 0., 1., 1.),
                         tuple((p, q) for p, q in zip(ARCH+((3., 0., 0.),), lifted(ARCH+((3., 0., 0.),), (0., 0., 1.)))))
    assert plane_patch_wedges({1: spans, 2: GROUND}, loops, check=lambda: None) == {}
    # A pair already admitted as same-plane is left to S1.
    assert wedges(A, BezierPath(ARCH), BezierPath(ARCH), exclude={frozenset((1, 2))}) == {}


# --- the field ------------------------------------------------------------------------------

def field(model, faces, *, opt_in=True):
    from anygeometry.local_approximation_field import query_local_approximation_field
    if not opt_in:
        return query_local_approximation_field(model, faces, relative_accuracy=.01, scale_error=.02, policy_floor=1e-8)
    with experimental_joint_wedge():
        return query_local_approximation_field(model, faces, relative_accuracy=.01, scale_error=.02, policy_floor=1e-8)


def test_joint_wedge_opt_in_is_off_by_default_and_scoped():
    assert not joint_wedge_enabled()
    with experimental_joint_wedge():
        assert joint_wedge_enabled()
        with experimental_joint_wedge():
            assert joint_wedge_enabled()
        assert joint_wedge_enabled()
    assert not joint_wedge_enabled()


@pytest.mark.slow   # about 10 min: the spatial stage refuses only at its budget, as on main
def test_field_without_the_opt_in_refuses_an_angled_joint_as_on_main():
    # Decision 163: default off. The vertical wall issues a JointWedge only with the opt-in
    # (test below); without it the pair stays a spatial competitor and refuses as on main.
    # The fast check that the admission is not even called is in test_local_same_plane_spatial.
    model, wall_face, ground, edge = straight_wall()
    with pytest.raises(LocalApproximationNotCertified, match='local spatial clearance budget exhausted'):
        field(model, (wall_face, ground), opt_in=False)


def straight_wall(vector=(0., 0., 1.), middle=(1., 0.)):
    """A plane square whose edge y = 0 is a straight spline, and a wall extruded from it."""
    import anygeometry as owner
    model = owner.GeometryModel()
    a, b, c, d = (model.add_point(*p) for p in ((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., 0.)))
    k = model.add_point(middle[0], middle[1], 0.)
    ab = model.add_spline(a, (k,), b)
    bc, cd, da = model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)
    ground = model.add_face((ab, bc, cd, da), surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    wall_face = model.extrude((ab,), vector)[0]
    model.add_sheet((ground,)); model.add_sheet((wall_face,))
    return model, wall_face, ground, ab


def joint_rows(result, face, other):
    return {record for f, box, clearance, proof in result.spatial_ledger if f == face
            for o, kind, record in proof if o == other and kind == JOINT_WEDGE}


def check_promise(result, wall_face, ground, edge):
    # Every tile of either face carries the joint row for the other, all with one record.
    for face, other in ((wall_face, ground), (ground, wall_face)):
        for f, box, clearance, proof in result.spatial_ledger:
            if f == face:
                assert [kind for o, kind, record in proof if o == other] == [JOINT_WEDGE]
    records = joint_rows(result, wall_face, ground) | joint_rows(result, ground, wall_face)
    assert len(records) == 1
    record, = records
    assert type(record) is JointWedge
    assert (record.patch_face, record.plane_face, record.edge) == (wall_face, ground, edge)
    assert record.acknowledgement == JOINT_WEDGE_ACKNOWLEDGEMENT == 'experimental_joint_wedge'
    limits = {face: max(limit for box, limit, upper in rows) for face, matrix, rows in result.face_tiles}
    assert (record.patch_limit_upper, record.plane_limit_upper) == (limits[wall_face], limits[ground])
    # Every limit a consumer can be given for a face is at most its largest face-tile limit.
    from anygeometry.local_approximation_field import _planning_limit
    for face in (wall_face, ground):
        assert _planning_limit(result, face) <= limits[face]
    total = record.patch_limit_upper+record.plane_limit_upper
    assert record.band_upper == total/record.slope_lower
    assert record.reach_upper == record.band_upper+total < record.edge_clearance_lower
    assert all(limit <= result.clearance_lower/10 for face, matrix, rows in result.face_tiles
               for box, limit, upper in rows)
    return record


def test_field_issues_for_a_vertical_wall_on_a_straight_edge():
    # Regression: refused on ccc7d29 (spatial stage, the wall touches the plane along the edge).
    model, wall_face, ground, edge = straight_wall()
    record = check_promise(field(model, (wall_face, ground)), wall_face, ground, edge)
    assert record.slope_lower == 1


def test_field_issues_for_a_wall_leaning_at_45_degrees():
    # Regression: refused on ccc7d29.
    model, wall_face, ground, edge = straight_wall((0., 1., 1.))
    record = check_promise(field(model, (wall_face, ground)), wall_face, ground, edge)
    assert_slope(record.slope_lower, Q(1, 2))


def test_field_refuses_a_lean_whose_band_exceeds_the_edge_clearance():
    model, wall_face, ground, edge = straight_wall((0., -1., 2.**-30))
    with pytest.raises(LocalApproximationNotCertified, match='joint wedge reach is not below the trim clearance'):
        field(model, (wall_face, ground))


def arch_on_split_plane():
    """ANYmesher's mixed-face case: an arch splits the plane z = 0 into two faces, and a ruled
    wall stands on the arch. The arch ends are corners shared with the plane faces' straight
    edges, so every wall-plane pair also meets a third face at the joint's end vertices."""
    import anygeometry as owner
    model = owner.GeometryModel()
    a, b, c, d, e, f = (model.add_point(x, y, 0.) for x, y in ((0, 0), (3, 0), (3, 2), (0, 2), (0, .5), (3, .5)))
    p, q, top = (model.add_point(x, y, 0.) for x, y in ((.5, .5), (2.5, .5), (1.5, 1.5)))
    ab, bf, fq = model.add_line(a, b), model.add_line(b, f), model.add_line(f, q)
    arch = model.add_spline(p, (top,), q)
    pe, ea = model.add_line(p, e), model.add_line(e, a)
    fc, cd, de = model.add_line(f, c), model.add_line(c, d), model.add_line(d, e)
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    low = model.add_face((ab, bf, fq, arch, pe, ea), surface=plane)
    high = model.add_face((fc, cd, de, pe, arch, fq), surface=plane)
    wall_face = model.extrude((arch,), (0., 0., 1.))[0]
    model.add_sheet((low, high)); model.add_sheet((wall_face,))
    return model, wall_face, low, high, arch


def test_field_issues_for_a_wall_on_an_arch_splitting_a_plane():
    # Regression: refused on ccc7d29 (spatial stage, wall against both plane faces).
    model, wall_face, low, high, arch = arch_on_split_plane()
    result = field(model, (wall_face, low, high))
    for ground in (low, high):
        assert check_promise(result, wall_face, ground, arch).slope_lower == 1
    assert {kind for f, box, clearance, proof in result.spatial_ledger if f == low
            for o, kind, record in proof if o == high} == {'same_plane_shared_edge'}
    # Binding this field to prepared geometry (cell and boundary queries) is not exercised here:
    # on ccc7d29 binding already refuses any field on an extruded-spline wall ('local field
    # footprint changed its native chart'), independent of S2a.
