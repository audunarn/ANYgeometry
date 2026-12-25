from dataclasses import replace
from fractions import Fraction
from math import atan2, cos, dist, pi, sin, sqrt
import sys

import pytest
from numpy.testing import assert_array_equal

from anygeometry import Cone, Cylinder, GeometryError, GeometryModel, from_dict, query_intersection, to_dict
from anygeometry import material_arrangement, surfaces
from anygeometry.arrangement_geometry import LinePath
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.exact_predicates import Box
from anygeometry.material_arrangement import MaterialDomain, _float_cycle, arrange_material
from anygeometry.nurbs import NurbsCurve
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import (
    CylinderTrim, TrimMembershipRefusal, classify_point, experimental_trim_membership, trim_membership_enabled,
)
from anygeometry.rational_conic_span import RationalConicSpan


def _sector(*, reverse=False, scale=1, model=None, upper_cap=None):
    if model is None:
        model = GeometryModel()
    a, b, c, d, e, f = model.add_points(
        [(scale*x, scale*y, z) for z in (0, 2) for x, y in ((5, 0), (4, 3), (0, 5))]
    )
    bottom, end_ruling = model.add_arc(a, b, c), model.add_line(c, f)
    top = model.add_arc(d, e, f) if upper_cap is None else model.add_curve(d, f, upper_cap)
    loop = tuple(OrientedEdge(edge, forward) for edge, forward in (
        (bottom, True), (end_ruling, True),
        (top, False), (model.add_line(a, d), False),
    ))
    if reverse:
        loop = tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop))
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5, 2, 0, pi/2)
    return model, model.add_face_from_loop(loop, surface=support)


def _station(point):
    x, y, z = point
    return LinePath((x, y, z), (x, y, z+1))


def _sector_with_hole():
    from anygeometry.serialization import _checksum

    model, face_id = _sector()
    a, b, c, d, e, f = model.add_points([
        (x, y, z) for z in (.5, 1.5)
        for x, y in ((4, 3), (sqrt(12.5), sqrt(12.5)), (3, 4))
    ])
    hole = [
        [model.add_line(a, d), True], [model.add_arc(d, e, f), True],
        [model.add_line(c, f), False], [model.add_arc(a, b, c), False],
    ]
    document = to_dict(model)
    face = next(face for face in document["faces"] if face["id"] == face_id)
    # Serialize a reversed loop to exercise authored hole binding after reload.
    face["holes"] = [hole]
    document["checksum"] = _checksum(document)
    return from_dict(document), face_id


@pytest.mark.parametrize("support_type",[Cylinder,Cone])
def test_certified_angular_edge_query_does_not_require_planar_backend(support_type,monkeypatch):
    if support_type is Cylinder:
        model,face_id = _sector()
        height,y,root = 1.,4.,3.
    else:
        model = GeometryModel()
        a,b,c,d,e,f = model.add_points((k*x,k*y,z) for k,z in ((1,0),(2,2)) for x,y in ((5,0),(4,3),(0,5)))
        loop = tuple(OrientedEdge(edge,forward) for edge,forward in (
            (model.add_arc(a,b,c),True),(model.add_line(c,f),True),
            (model.add_arc(d,e,f),False),(model.add_line(a,d),False),
        ))
        face_id = model.add_face_from_loop(loop,surface=Cone((0,0,0),(0,0,1),(1,0,0),5,10,2,0,pi/2))
        height,y,root = 1.,6.,4.5
    start,end = model.add_points(((root-1,y,height),(root+1,y,height)))
    edge = model.handle("edge",model.add_line(start,end))
    face = model.handle("face",face_id)
    before = to_dict(model)

    def forbid_snap(*_args):
        pytest.fail("certified angular edge query reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_trim_membership(),experimental_angular_patch():
        baseline = query_intersection(model,edge,face)
        assert baseline.classified and baseline.components[0].witnesses==((root,y,height),)
        monkeypatch.setitem(sys.modules,"shapely",None)
        same = query_intersection(model,edge,face)
        reverse = query_intersection(model,face,edge)
        assert same==baseline
        assert reverse.kind is same.kind
        assert reverse.components[0].witnesses==same.components[0].witnesses
        assert reverse.components[0].first_parameter==same.components[0].second_parameter
    assert to_dict(model)==before


def test_reloaded_cylinder_hole_preserves_both_sides_of_outer_ruling(monkeypatch):
    model, face_id = _sector_with_hole()
    assert not model.validate_topology()

    def inversion(*args):
        pytest.fail("authored cylinder with hole fell through to UV inversion")

    monkeypatch.setattr(MaterialDomain, "uv", inversion)
    with experimental_trim_membership(), experimental_angular_patch():
        domain = MaterialDomain.from_model(model, face_id)
        t, tolerance = Fraction(1, 2**48), Fraction(1, 2**55)
        for sign, expected in ((-1, False), (1, True)):
            curve = NurbsCurve(2, (0., 0., 0., 1., 1., 1.),
                               ((5., 0., 1.), (5., sign*5., 1.), (0., sign*5., 1.)),
                               (1., 1., 2.))
            x, y = 5*(1-t*t)/(1+t*t), sign*10*t/(1+t*t)
            assert x*x+y*y == 25 and abs(y) > tolerance and x > 4 and abs(y) < 1
            for boundary in (False, True):
                assert domain.contains(curve, float(t), tolerance, boundary=boundary) is expected


@pytest.mark.parametrize("reload_alias",[False,True])
def test_public_cylinder_native_chart_copy_preserves_projection_and_membership(reload_alias,monkeypatch):
    model,face_id = _sector_with_hole()
    charted = model.clone(preserve_identity=True)
    support = charted.faces[face_id].surface
    charted.set_face_parameterization(face_id,support if reload_alias else replace(support))
    if reload_alias:
        charted = from_dict(to_dict(charted))
    assert charted.faces[face_id].surface is not charted.faces[face_id].parameterization
    doc = to_dict(charted)

    def forbid_snap(*_args):
        pytest.fail("public cylinder admission reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    parameters = ((.1,.5),(.45,.5))
    targets = tuple(model.face_support_point(face_id,*uv) for uv in parameters)
    with experimental_trim_membership(),experimental_angular_patch():
        expected = tuple(model.face_contains_uv(face_id,uv) for uv in parameters)
        assert expected == (True,False)
        assert tuple(charted.face_contains_uv(face_id,uv) for uv in parameters) == expected
        for target in targets:
            for actual,reference in zip(charted.project_to_face(face_id,target),
                                         model.project_to_face(face_id,target),strict=True):
                assert_array_equal(actual,reference)
        for actual,reference in zip(charted.project_to_face_many(face_id,targets),
                                     model.project_to_face_many(face_id,targets),strict=True):
            assert_array_equal(actual,reference)
        assert tuple(charted.project_to_face(face_id,targets[1])[0])==(4.,3.,1.)
    assert to_dict(charted)==doc


@pytest.mark.parametrize("changed_runtime",[False,True])
def test_public_cylinder_native_chart_copy_refuses_different_map(changed_runtime,monkeypatch):
    model,face_id = _sector_with_hole()
    support = model.faces[face_id].surface
    chart = replace(support) if changed_runtime else replace(support,start_angle=support.start_angle+.01)
    if changed_runtime:
        object.__setattr__(chart,"_circumferential",-chart.circumferential_direction)
    model.set_face_parameterization(face_id,chart)
    doc = to_dict(model)

    def forbid_snap(*_args):
        pytest.fail("unbound public cylinder chart reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    uv = (.1,.5)
    point = model.face_support_point(face_id,*uv)
    diagnostic = "uncertified_stored_frame" if changed_runtime else "evaluable and authored cylinder differ"
    with experimental_trim_membership(),experimental_angular_patch():
        with pytest.raises(GeometryError,match=diagnostic):
            model.face_contains_uv(face_id,uv)
        with pytest.raises(GeometryError,match=diagnostic):
            model.project_to_face(face_id,point)
        with pytest.raises(GeometryError,match=diagnostic):
            model.project_to_face_many(face_id,(point,))
    assert to_dict(model)==doc


@pytest.mark.parametrize("reverse",[False,True])
def test_horizontal_elliptic_cap_binds_exact_outer_ruling_after_reload(reverse,monkeypatch):
    cap = EllipticArc((0,0,2),(5,0,0),(0,5,0),0,pi/2)
    model,face_id = _sector(reverse=reverse,upper_cap=cap)
    saved = to_dict(model)
    model = from_dict(saved)
    assert not model.validate_topology()

    def inversion(*args):
        pytest.fail("horizontal elliptic cap fell through to rounded UV inversion")

    monkeypatch.setattr(MaterialDomain,"uv",inversion)
    with experimental_trim_membership(),experimental_angular_patch():
        domain = MaterialDomain.from_model(model,face_id)
        proof = domain._r4_trim_certificate()
        assert type(proof) is CylinderTrim
        parameter,tolerance = Fraction(1,2**48),Fraction(1,2**55)
        for sign in (-1,1):
            station = RationalConicSpan((0,0,1),(5,0,0),(0,sign*5,0),(0,1))
            assert tuple(domain.contains(station,parameter,tolerance,boundary=flag)
                         for flag in (False,True)) == (sign>0,sign>0)
        ruling = _station((5,0,1))
        assert tuple(domain.contains(ruling,0,1e-12,boundary=flag)
                     for flag in (False,True)) == (False,True)
        assert model.face_contains_uv(face_id,(.25,.5))
        assert not model.face_contains_uv(face_id,(-.25,.5))
    assert to_dict(model)==saved


def test_horizontal_elliptic_cap_refuses_a_carrier_off_the_exact_cylinder():
    cap = EllipticArc((0,0,2),(5+2.**-34,0,0),(0,5,0),0,pi/2)
    model,face_id = _sector(upper_cap=cap)
    with experimental_trim_membership(),experimental_angular_patch():
        with pytest.raises(TrimMembershipRefusal,match="no exact circular projection"):
            MaterialDomain.from_model(model,face_id)


@pytest.mark.parametrize("split",[False,True])
@pytest.mark.parametrize("reverse",[False,True])
def test_horizontal_nurbs_cap_certifies_its_authored_span_after_reload(split,reverse,monkeypatch):
    # Knot insertion into the quarter circle at 1/2 in homogeneous form.
    # Radius 15 makes every resulting control and weight binary64-exact.
    if split:
        knots = (0,0,0,.5,.5,1,1,1)
        controls = ((15,0,2),(15,7.5,2),(9,12,2),(5,15,2),(0,15,2))
        weights = (1,1,1.25,1.5,2)
    else:
        knots = (0,0,0,1,1,1)
        controls = ((15,0,2),(15,15,2),(0,15,2))
        weights = (1,1,2)
    curve = NurbsCurve(2,knots,controls,weights,domain=(1,0) if reverse else (0,1))
    model = GeometryModel()
    a,b,c,d,e = model.add_points(((15,0,0),(12,9,0),(0,15,0),(0,15,2),(15,0,2)))
    cap = model.add_curve(d,e,curve) if reverse else model.add_curve(e,d,curve)
    loop = tuple(OrientedEdge(edge,forward) for edge,forward in (
        (model.add_arc(a,b,c),True),(model.add_line(c,d),True),(cap,reverse),(model.add_line(a,e),False),
    ))
    face = model.add_face_from_loop(loop,surface=Cylinder((0,0,0),(0,0,1),(1,0,0),15,2,0,pi/2))
    saved = to_dict(model)
    model = from_dict(saved)
    assert not model.validate_topology()
    with experimental_trim_membership(),experimental_angular_patch():
        domain = MaterialDomain.from_model(model,face)
        proof = domain._r4_trim_certificate()
        assert type(proof) is CylinderTrim and proof.boundary_error==0
        bound = model.edges[cap].curve
        assert bound.exact_point(Fraction(1,2))==(9,12,2)
        assert domain.uv(bound,Fraction(1,2))==pytest.approx((atan2(12,9)/(pi/2),1))

        def inversion(*args):
            pytest.fail("horizontal NURBS cap fell through to rounded UV membership")

        monkeypatch.setattr(MaterialDomain,"uv",inversion)
        tolerance = Fraction(1,2**55)
        for sign in (-1,1):
            station = RationalConicSpan((0,0,1),(15,0,0),(0,sign*15,0),(0,1))
            assert tuple(domain.contains(station,Fraction(1,2**48),tolerance,boundary=flag)
                         for flag in (False,True)) == (sign>0,sign>0)
            chart = (sign*Fraction(1,2**48),Fraction(1,2))
            assert tuple(domain.contains_loop(domain.boundaries[0],chart,tolerance,boundary=flag)
                         for flag in (False,True)) == (sign>0,sign>0)
        for station,parameter in ((_station((15,0,1)),0),(bound,Fraction(1,2))):
            assert tuple(domain.contains(station,parameter,tolerance,boundary=flag)
                         for flag in (False,True)) == (False,True)
    assert to_dict(model)==saved


def test_horizontal_nurbs_cap_fitting_both_endpoints_must_prove_its_circle():
    curve = NurbsCurve(2,(0,0,0,1,1,1),((5,0,2),(5,5+2.**-34,2),(0,5,2)),(1,1,2))
    model,face = _sector(upper_cap=curve)
    with experimental_trim_membership(),experimental_angular_patch():
        with pytest.raises(TrimMembershipRefusal,match="does not prove an exact circular cylinder carrier"):
            MaterialDomain.from_model(model,face)


def test_horizontal_nurbs_cap_refuses_the_exact_circle_outside_its_minor_wedge():
    from anygeometry.r4_partitioned_caps import certificate

    curve = NurbsCurve(2,(0,0,0,.25,.25,.75,.75,1,1,1),
                       ((5,0,2),(5,-5,2),(0,-5,2),(-5,-5,2),(-5,0,2),(-5,5,2),(0,5,2)),
                       (1,1,2,2,4,4,8))
    model,face = _sector()
    original = model.faces[face]
    old = model.edges[original.loop[2].edge]
    cap = model.add_curve(old.start,old.end,curve)
    loop = (*original.loop[:2],OrientedEdge(cap,False),original.loop[3])
    with experimental_trim_membership(),experimental_angular_patch():
        with pytest.raises(TrimMembershipRefusal,match="does not traverse its authored minor wedge"):
            certificate(model,face,original.surface,loop)


def test_cylinder_hole_inverts_the_hole_interior_and_preserves_boundary_flags():
    model, face_id = _sector_with_hole()
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        for point, expected in (
            ((5, 0, 1), (False, True)),       # outer ruling
            ((4, 3, 1), (False, True)),       # hole ruling
            ((3.5, 3.5, 1), (False, False)), # projected into hole
            ((3.5, 3.5, 0.25), (True, True)),
        ):
            assert tuple(domain.contains(_station(point), 0, .0625, boundary=flag)
                         for flag in (False, True)) == expected


def test_cylinder_chart_loop_membership_uses_each_bound_sector(monkeypatch):
    model,face_id = _sector_with_hole()

    def inversion(*args):
        pytest.fail("bound cylinder loop fell through to UV parity")

    monkeypatch.setattr(MaterialDomain,"uv",inversion)
    with experimental_trim_membership(),experimental_angular_patch():
        domain = MaterialDomain.from_model(model,face_id)
        outer,hole = domain.boundaries
        for boundary in (False,True):
            assert domain.contains_loop(outer,(.5,.5),1e-9,boundary=boundary)
            assert domain.contains_loop(hole,(.5,.5),1e-9,boundary=boundary)
            assert not domain.contains_loop(hole,(.5,.125),1e-9,boundary=boundary)
            at_ruling = (atan2(3,4)/(pi/2),.5)
            assert domain.contains_loop(hole,at_ruling,1e-9,boundary=boundary) is boundary
        with pytest.raises(TrimMembershipRefusal,match="lacks an authored trim certificate"):
            domain.contains_loop(tuple(reversed(outer)),(.5,.5),1e-9)


def test_bezier_roots_use_holed_cylinder_material_and_keep_true_tangency():
    from anygeometry.predicates import IntersectionKind

    model, face_id = _sector_with_hole()
    face = model.handle("face", face_id)
    inputs = (
        (((2, 2, .75), (3.5, 3.5, 1.25), (5, 5, .75)), IntersectionKind.DISJOINT),
        (((2, 2, .125), (3.5, 3.5, .375), (5, 5, .125)), IntersectionKind.CROSS),
        (((2.5, 5, .125), (4, 3, .375), (5.5, 1, .125)), IntersectionKind.TANGENT),
        (((3.875, 3, .125), (4.125, 3, .25), (3.875, 3, .375), (4.125, 3, .5)),
         IntersectionKind.CROSS),
    )
    with experimental_trim_membership():
        for points, expected in inputs:
            start, *controls, end = model.add_points(points)
            edge = model.handle("edge", model.add_spline(start, controls, end))
            forward = query_intersection(model, edge, face)
            reverse = query_intersection(model, face, edge)
            assert forward.kind is reverse.kind is expected, forward.diagnostics
            assert forward.certificate == reverse.certificate
            if expected is IntersectionKind.TANGENT:
                component, = forward.components
                assert component.witnesses == ((4., 3., .25),)


@pytest.mark.parametrize("points,expected,stations,witnesses", [
    (((4, 3, 1.5), (4.5, 3, 1), (3.5, 3, 1)), "cross", (0, 2/3), ((4, 3, 1.5), (4, 3, .5))),
    (((2, 3, 1), (4, 3, 1), (3, 3, 2)), "tangent", (2/3,), ((4, 3, 1),)),
    (((4, 3, 1.5), (4.5, 3, 1), (4, 3, .5)), "touch_point", (0, 1), ((4, 3, 1.5), (4, 3, .5))),
])
def test_arc_antipode_preserves_finite_root_identity(points, expected, stations, witnesses):
    model, face_id = _sector()
    edge = model.handle("edge", model.add_arc(*model.add_points(points)))
    face = model.handle("face", face_id)
    with experimental_trim_membership():
        forward = query_intersection(model, edge, face)
        reverse = query_intersection(model, face, edge)
    assert forward.kind.value == reverse.kind.value == expected, forward.diagnostics
    assert forward.certificate == reverse.certificate
    assert forward.certificate.complete
    assert forward.certificate.algorithm == "r4_certified_authored_arc_cylinder_trim"
    assert tuple(component.first_parameter[0] for component in forward.components) == pytest.approx(stations)
    assert tuple(component.witnesses[0] for component in forward.components) == witnesses


def test_authored_arc_uses_exact_chart_with_irrational_normal_length():
    model, face_id = _sector()
    # The ordered point differences have cross product (-1, 0, -2).
    # The via point is the symmetric midpoint and lies exactly on radius five.
    points = ((3, 2, 1.5), (4, 3, 1), (5, 2, .5))
    edge = model.handle("edge", model.add_arc(*model.add_points(points)))
    face = model.handle("face", face_id)
    with experimental_trim_membership():
        result = query_intersection(model, edge, face)
    assert result.kind.value == "cross", result.diagnostics
    assert result.certificate.complete
    component, = (item for item in result.components if item.witnesses == ((4., 3., 1.),))
    assert component.first_parameter == pytest.approx((.5,))


@pytest.mark.parametrize("reverse", [False, True])
def test_holed_cylinder_orders_authored_cycles_without_float_hole_ownership(monkeypatch, reverse):
    from anygeometry import material_arrangement
    from anygeometry.serialization import _checksum

    model, face_id = _sector_with_hole()
    document = to_dict(model)
    if reverse:
        face = next(face for face in document["faces"] if face["id"] == face_id)
        for loop in (face["loop"], *face["holes"]):
            loop[:] = [[edge, not forward] for edge, forward in reversed(loop)]
        document["checksum"] = _checksum(document)
        model = from_dict(document)

    def reject_float(*args, **kwargs):
        pytest.fail("holed cylinder fell through to rounded cycle or hole ownership")

    monkeypatch.setattr(material_arrangement, "_float_material_cells", reject_float)
    monkeypatch.setattr(MaterialDomain, "area_loop", reject_float)
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        result = arrange_material(domain, (), tolerance=1e-6)
    cell, = result.cells
    hole, = cell.holes
    assert result.orientation == (-1 if reverse else 1)
    assert result.area == pytest.approx(1-(atan2(4, 3)-atan2(3, 4))/pi)
    assert tuple(sorted(result.paths[index].source_edge for index, _ in cell.outer)) == tuple(
        sorted(use.edge for use in model.faces[face_id].loop))
    assert tuple(sorted(result.paths[index].source_edge for index, _ in hole)) == tuple(
        sorted(use.edge for use in model.faces[face_id].holes[0]))
    assert all(forward is not reverse for _, forward in cell.outer + hole)
    assert to_dict(model) == document


def test_holed_cylinder_refuses_unbound_generated_trace_before_ordering():
    from anygeometry.material_arrangement import ArrangementPath

    model, face_id = _sector_with_hole()
    document = to_dict(model)
    trace = ArrangementPath(LinePath((4, 3, 0), (4, 3, 2)))
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        with pytest.raises(TrimMembershipRefusal, match="generated holed-cylinder incidence requires source events"):
            arrange_material(domain, (trace,), tolerance=1e-6)
        with pytest.raises(GeometryError, match="predicate budget exhausted"):
            arrange_material(domain, (), tolerance=1e-6, max_predicates=1)
    assert to_dict(model) == document


def test_cylinder_hole_without_a_source_binding_refuses():
    model, face_id = _sector_with_hole()
    legacy_domain = MaterialDomain.from_model(model, face_id)
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="hole_source"):
        legacy_domain.contains(_station((4, 3, 1)), 0, .0625)


def test_cylinder_hole_band_uncertainty_refuses_for_both_boundary_flags():
    model, face_id = _sector_with_hole()
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        tolerance = Fraction(1, 2**55)
        assert domain._r4_trim_certificate().holes[0].boundary_error > tolerance
        for boundary in (False, True):
            with pytest.raises(TrimMembershipRefusal, match="common_verdict"):
                domain.contains(_station((4, 3, 1)), 0, tolerance, boundary=boundary)


def test_public_trim_queries_use_authored_loops_after_reload(monkeypatch):
    model, face_id = _sector_with_hole()
    angular_step = 2**-43
    first = atan2(3, 4)
    ruling_target = (5*cos(first + angular_step), 5*sin(first + angular_step), 1.)
    cap_target = (3.5*sqrt(2), 3.5*sqrt(2), .5 + 2**-20)
    outer_target = (5., -angular_step, 1.)

    def sampled_chart(*args):
        pytest.fail("certified public trim decision used sampled UV loops")

    monkeypatch.setattr(GeometryModel, "face_trim_loops_uv", sampled_chart)
    with experimental_trim_membership(), experimental_angular_patch():
        assert model.face_contains_uv(face_id, (.1, .5))
        assert not model.face_contains_uv(face_id, (.5, .5))
        projected, uv, distance = model.project_to_face(face_id, ruling_target)
        assert tuple(projected) == (4., 3., 1.)
        assert uv == pytest.approx((first/(pi/2), .5))
        assert distance == dist(projected, ruling_target) > 0
        points, _, distances = model.project_to_face_many(face_id, [ruling_target, cap_target, outer_target])
        assert tuple(points[0]) == tuple(projected)
        assert distances[0] == distance
        assert tuple(points[1]) == pytest.approx((5/sqrt(2), 5/sqrt(2), .5))
        assert tuple(points[2]) == (5., 0., 1.)
        assert distances[2] == angular_step


def test_public_cylinder_projection_refuses_distinct_equal_minima():
    model, face_id = _sector()
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="cylinder_projection"):
        model.project_to_face(face_id, (-1., -1., 1.))


def test_default_membership_and_experimental_context_restored(monkeypatch):
    model, face_id = _sector()
    original = MaterialDomain.uv
    calls = []

    def record(self, curve, parameter):
        calls.append((curve, parameter))
        return original(self, curve, parameter)

    monkeypatch.setattr(MaterialDomain, "uv", record)
    default_domain = MaterialDomain.from_model(model, face_id)
    assert default_domain.contains(_station((3, 4, 1)), 0, .125)
    assert not calls
    calls.clear()
    with experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        assert domain.contains(_station((3, 4, 1)), 0, .125)
        assert not calls
        assert coverage["decision:station:Interior"] == 1
    assert not trim_membership_enabled()
    assert domain.contains(_station((3, 4, 1)), 0, .125)
    assert not calls


@pytest.mark.parametrize("reverse", [False, True])
def test_normal_station_equality_both_flags_and_corner(reverse, monkeypatch):
    model, face_id = _sector(reverse=reverse)
    with experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        assert domain._r4_trim_certificate().boundary_error == 0

        def inversion(*args):
            pytest.fail("admitted membership fell through to UV inversion")

        monkeypatch.setattr(MaterialDomain, "uv", inversion)
        cap = _station((3, 4, -.125))
        assert domain.contains(cap, 0, .125, boundary=True)
        assert not domain.contains(cap, 0, .125, boundary=False)
        corner = _station((5, -.0008, -.0008))
        assert not domain.contains(corner, 0, .001)
        assert domain.contains(corner, 0, .0012)
        assert coverage["decision:station:Boundary"] == 3
        assert coverage["decision:station:Exterior"] == 1


def test_refusal_propagates_when_representations_disagree(monkeypatch):
    shift = Fraction(1, 2**34)
    model, face_id = _sector(scale=float(1 + shift))
    with experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        assert domain._r4_trim_certificate().boundary_error == 5*shift

        def inversion(*args):
            pytest.fail("a refusal fell through to chart inversion")

        monkeypatch.setattr(MaterialDomain, "uv", inversion)
        with pytest.raises(TrimMembershipRefusal, match="common_verdict"):
            domain.contains(_station((5, 0, 1)), 0, shift)
        with pytest.raises(TrimMembershipRefusal, match="station_curve"):
            domain.contains(object(), .5, .125)
        with pytest.raises(TrimMembershipRefusal, match="domain_binding"):
            replace(domain, boundaries=()).contains(_station((5, 0, 1)), 0, .125)
        assert coverage["refusal:common_verdict"] == 1


def test_world_query_enclosure_needs_one_common_outcome():
    model, face_id = _sector()
    with experimental_trim_membership():
        certificate = MaterialDomain.from_model(model, face_id)._r4_trim_certificate()
        exact = classify_point(certificate, (3, 4, Fraction(-1, 8)), Fraction(1, 8))
        assert exact.state == "Boundary"
        with pytest.raises(TypeError, match="explicitly map"):
            bool(exact)
        with pytest.raises(TrimMembershipRefusal, match="common_verdict"):
            classify_point(certificate, (3, 4, Box(Fraction(-1, 4), Fraction(0))), Fraction(1, 8))


def test_cap_at_projected_band_limit_refuses_on_both_public_routes():
    from anygeometry import ConnectionIntent, plan_intersections, query_intersection, to_dict
    from anygeometry.predicates import IntersectionKind
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.tolerance import TolerancePolicy

    tolerance = 2.0**-29
    shift = 2.0**-34
    model = GeometryModel(tolerance=TolerancePolicy(length=tolerance, relative_length=2.0**-100))
    assert model.tolerance.effective_length(32.0) == tolerance
    model, face_id = _sector(scale=1 + shift, model=model)
    corners = [(-9, -9), (9, -9), (9, 9), (-9, 9)]
    plate_id = model.add_plate(model.add_points([(x, y, -tolerance) for x, y in corners]))
    pair = [model.handle("face", i) for i in (plate_id, face_id)]
    before = to_dict(model)
    # At a mid-arc nominal station the projected cap is exactly tolerance away.
    # The concentric authored cap has additional radial displacement 5*shift.
    assert Fraction(tolerance)**2 + (5*Fraction(shift))**2 > Fraction(tolerance)**2
    with experimental_angular_patch(), experimental_trim_membership():
        result = query_intersection(model, *pair)
        assert result.kind is IntersectionKind.UNCLASSIFIED
        assert any("axial end" in message for message in result.diagnostics)
        with pytest.raises(GeometryError, match="axial end"):
            plan_intersections(model, pair, policy=ConnectionIntent.CONNECT)
    assert to_dict(model) == before


def test_float_cycle_uses_original_probe_and_cancellation_propagates():
    model, face_id = _sector()
    with experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        loop = domain.boundaries[0]
        chain = tuple((index, True) for index in range(len(loop)))
        assert _float_cycle(domain, loop, chain, 1e-6, 1e-8) is not None
        assert coverage["decision:cycle_probe:Interior"] == 1
        with pytest.raises(GeometryError, match="cancelled"):
            arrange_material(domain, (), tolerance=1e-6, cancellation_check=lambda: True)


def test_non_cylinder_is_explicitly_outside_experiment():
    model = GeometryModel()
    face_id = model.add_plate(model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))))
    with experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        assert domain._r4_trim_certificate() is None
        assert domain.contains(_station((.5, .5, 0)), 0, 1e-9)
        assert coverage["outside_scope:support"] == 1

def test_lower_cap_via_resolves_agreement_and_keeps_exact_disagreement():
    shift = Fraction(1, 2**34)
    model, face_id = _sector(scale=float(1 + shift))
    dz = 32 * shift
    point = (4*(1+shift), 3*(1+shift), -dz)
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        certificate = domain._r4_trim_certificate()
        for tolerance, expected in ((dz-shift, "Exterior"), (dz+shift, "Boundary")):
            assert classify_point(certificate, point, tolerance).state == expected
            assert domain.contains(_station(point), 0, tolerance) == (expected == "Boundary")
            assert not domain.contains(_station(point), 0, tolerance, boundary=False)
        with pytest.raises(TrimMembershipRefusal, match="common_verdict"):
            classify_point(certificate, point, dz)
        with pytest.raises(TrimMembershipRefusal, match="common_verdict"):
            domain.contains(_station(point), 0, dz)

@pytest.mark.parametrize("reverse", [False, True])
def test_early_station_bounds_enclose_canonical_distance(reverse):
    from anygeometry.exact_predicates import Canonical
    from anygeometry.r4_trim_membership import _projected_distance, _start_clearance

    model, face_id = _sector(reverse=reverse)
    with experimental_trim_membership():
        certificate = MaterialDomain.from_model(model, face_id)._r4_trim_certificate()
        engine = Canonical(4)
        cover = set()
        for x, y in ((3, 4), (4, 3), (-1, 4), (4, -1), (5, 0), (0, 0), (9, 9)):
            for z in (-1, 0, Fraction(1, 8), 1, 2, 3):
                station = _station((x, y, z))
                early = _start_clearance(certificate, station, Fraction(1, 8))
                if early is None:
                    cover.add("fallback")
                    continue
                direct = _projected_distance(engine, certificate, Fraction(x), Fraction(y), Fraction(z))
                bounds = early.projected_distance_squared
                assert bounds.lo <= direct.lo <= direct.hi <= bounds.hi
                assert classify_point(certificate, (x, y, z), Fraction(1, 8)).state == early.state
                cover.add(early.state)
        assert cover == {"Interior", "Exterior", "Boundary", "fallback"}


@pytest.mark.parametrize("y, expected", [
    (.125, "cross"), (0, "touch_point"), (.125, "disjoint"),
])
def test_default_spline_cylinder_query_uses_certified_trim_in_both_orders(y, expected, monkeypatch):
    from anygeometry import curved_intersections

    model, face_id = _sector()
    x = {"cross": (-6., 0., 6.), "touch_point": (4., 5., 6.), "disjoint": (-6., -2.5, 1.)}[expected]
    start, control, end = model.add_points((u, y, 1.) for u in x)
    edge = model.handle("edge", model.add_spline(start, (control,), end))
    face = model.handle("face", face_id)
    before = to_dict(model)

    def sampled(*args, **kwargs):
        pytest.fail("the default spline/cylinder query reached sampled qualification")

    monkeypatch.setattr(curved_intersections, "_curve_surface_samples", sampled)
    monkeypatch.setattr(curved_intersections, "_support_trim_loops", sampled)
    assert not trim_membership_enabled()
    forward = query_intersection(model, edge, face)
    reverse = query_intersection(model, face, edge)
    assert forward.kind.value == reverse.kind.value == expected
    assert len(forward.components) == (0 if expected == "disjoint" else 1)
    assert forward.certificate.algorithm == reverse.certificate.algorithm == "r4_certified_bezier_cylinder_trim"
    assert tuple(component.witnesses for component in forward.components) == tuple(
        component.witnesses for component in reverse.components)
    for first, second in zip(forward.components, reverse.components, strict=True):
        assert first.first_parameter == second.second_parameter
        assert first.second_parameter == second.first_parameter
    assert to_dict(model) == before


@pytest.mark.parametrize("degree, expected", [(4, "cross"), (8, "cross"), (20, "cross"), (21, "unclassified")])
def test_default_spline_cylinder_query_refuses_an_unbound_degree(degree, expected, monkeypatch):
    # Above degree three the exact roots refuse; up to degree 20 the proved contacts answer.
    from anygeometry import curved_intersections

    model, face_id = _sector()
    start, *controls, end = model.add_points((4. + 2. * at / degree, .125, 1.) for at in range(degree + 1))
    edge = model.handle("edge", model.add_spline(start, controls, end))
    face = model.handle("face", face_id)

    def sampled(*args, **kwargs):
        pytest.fail("a refused polynomial query fell through to sample-based qualification")

    monkeypatch.setattr(curved_intersections, "_curve_surface_samples", sampled)
    for operands in ((edge, face), (face, edge)):
        result = query_intersection(model, *operands)
        assert result.kind.value == expected
        if expected == "cross":
            component, = result.components
            parameter = component.first_parameter if operands[0] is edge else component.second_parameter
            # The curve is a straight line in x; it meets the radius 5 at y = 1/8.
            assert 4. + 2. * parameter[0] == pytest.approx((25. - .125 ** 2) ** .5, abs=1e-9)
        else:
            assert not result.components
            assert any("degree at most three" in value for value in result.diagnostics)


def test_default_spline_cylinder_query_keeps_bounded_disjoint_shortcut(monkeypatch):
    from anygeometry import curved_intersections

    model, face_id = _sector()
    a, b, c, d, e = model.add_points(((4., -2., 1.), (4.5, -2., 1.), (5., -2., 1.),
                                    (5.5, -2., 1.), (6., -2., 1.)))
    edge = model.handle("edge", model.add_spline(a, (b, c, d), e))
    face = model.handle("face", face_id)

    def solve(*args, **kwargs):
        pytest.fail("a separated bounds pair reached the surface root solver")

    monkeypatch.setattr(curved_intersections, "_r4_certified_curve_face", solve)
    result = query_intersection(model, edge, face)
    assert result.kind.value == "disjoint"
    assert result.diagnostics == ("curve_outside_face_bounds",)
    assert result.certificate.separation_bound > result.tolerance_used


@pytest.mark.parametrize("exponent", [31, 32, 33])
def test_a_curve_station_and_its_published_point_must_agree(exponent):
    """Codex fold-merge r1 HIGH: an authored-trim station (here a folded CylinderIntersectionCurve) was classified
    from its exact point only. At t = 1 - 2**-33 the exact point is on the boundary band and the published
    ``curve.evaluate(t)`` outside it, and ``contains`` answered True. The exact and published points must now give
    one answer, else a typed refusal (owner decisions 13 and 26)."""
    import math
    from fractions import Fraction as F

    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.exact_predicates import Canonical
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_fold_station import fold_station_jet
    from anygeometry.r4_trim_membership import (TrimMembershipRefusal, classify_point, classify_station,
                                                experimental_trim_membership)

    model, face = _sector()
    first = Cylinder((0, 0, -2), (0, 0, 1), (1, 0, 0), 5., 4.)
    second = Cylinder((-5, 0, 0), (1, 0, 0), (0, 1, 0), 3., 10.)
    curve = CylinderIntersectionCurve(first, second, 0., math.asin(.6), -1, "right_square")
    t = 1-2**-exponent
    with experimental_trim_membership(), experimental_angular_patch():
        domain = MaterialDomain.from_model(model, face)
        certificate = domain._r4_trim_certificate(require_cylinder=True)
        z = fold_station_jet(Canonical(1), curve, t)[0][2]
        published = tuple(map(float, curve.evaluate(t)))
        tolerance = float((-(z.lo+z.hi)/2-F(published[2]))/2)
        states = classify_station(certificate, curve, t, tolerance).state, classify_point(certificate, published, tolerance).state
        assert states[0] != states[1]           # the band edge lies between the two points
        with pytest.raises(TrimMembershipRefusal, match="published"):
            domain.contains(curve, t, tolerance)
