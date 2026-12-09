from fractions import Fraction as F
from math import pi, sqrt

import numpy as np
import pytest

from anygeometry import Cone, GeometryModel
from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.entities import OrientedEdge
from anygeometry.material_arrangement import MaterialDomain, arrange_material
from anygeometry.r4_cone_trim import _segment_distance_squared
from anygeometry.r4_trim_membership import (
    TrimMembershipRefusal, classify_left_probe, classify_point, experimental_trim_membership,
)


def frustum(sweep=pi/2, *, height=2, r1=10, mirrored=False, reverse=False, via=(4,3)):
    model = GeometryModel()
    sign = -1 if mirrored else 1
    points = [(k*x,sign*k*y,z) for k,z in ((1,0),(2,height))
              for x,y in ((5,0),via,(0,5))]
    a,b,c,d,e,f = model.add_points(points)
    edges = model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(d,e,f),model.add_line(a,d)
    uses = tuple(OrientedEdge(i,on) for i,on in zip(edges,(True,True,False,False)))
    if reverse:
        uses = tuple(OrientedEdge(use.edge,not use.forward) for use in reversed(uses))
    support = Cone((0,0,0),(0,0,1),(1,0,0),5,r1,height,0,sweep)
    face = model.add_face_from_loop(uses,surface=support)
    return model,face


@pytest.mark.parametrize("sweep", [pi/2, pi/2+1e-6])
@pytest.mark.parametrize("reverse", [False, True])
def test_gap_survives_source_station_and_boundary_policy(sweep, reverse):
    model, face=frustum(sweep,reverse=reverse)
    with experimental_trim_membership():
        domain=MaterialDomain.from_model(model,face)
        for sign in (-1,1):
            curve=BezierPath(((7.5,0.,1.),(7.5,sign*7.5,1.),(0.,sign*15.,4.)))
            parameter=F(1,2**48)
            p=tuple(sum(F(row[i])*w for row,w in zip(curve.controls,
                    ((1-parameter)**2,2*parameter*(1-parameter),parameter**2))) for i in range(3))
            # The quadratic station is exactly on this frustum, before binary64 output.
            assert p[0]**2+p[1]**2 == (5+F(5,2)*p[2])**2
            assert [domain.contains(curve,parameter,F(1,2**55),boundary=b) for b in (False,True)]==[sign>0]*2
            assert [domain.contains(curve,parameter,F(1,2**43),boundary=b) for b in (False,True)]==[False,True]
            state=classify_point(domain._r4_trim_certificate(),p,F(1,2**55)).state
            assert state==("Interior" if sign>0 else "Exterior")


def test_exact_finite_generatrix_quadratic_and_clamps():
    a,b=(F(1),F(0),F(0)),(F(2),F(0),F(1))
    # The point at pi/3 has y² = 27/16; y contributes the same constant at every station.
    q=(F(3,4),F(0),F(1,2))
    assert _segment_distance_squared(q,a,b)+F(27,16)==F(63,32)
    assert _segment_distance_squared((0,0,0),a,b)==1
    assert _segment_distance_squared((3,0,2),a,b)==2


def test_source_probe_uses_sloped_metric_and_varying_radius():
    model,face=frustum()
    with experimental_trim_membership():
        c=MaterialDomain.from_model(model,face)._r4_trim_certificate()
        for z_end,expected in ((2,"Exterior"),(0,"Interior")):
            p=LinePath((7.5,0.,1.),(7.5,0.,z_end))
            assert classify_left_probe(c,p,0,1e-6,1e-6).state==expected
        along_angle=LinePath((7.5,0.,1.),(7.5,1.,1.))
        assert classify_left_probe(c,along_angle,0,1e-6,1e-6).state=="Boundary"


@pytest.mark.parametrize("sweep,mirrored",[(pi/2,False),(pi/2+1e-6,False),(-pi/2,True)])
def test_public_chart_projection_and_finite_boundary(monkeypatch,sweep,mirrored):
    model,face=frustum(sweep,mirrored=mirrored)
    sign=-1 if mirrored else 1
    def forbidden(*args,**kwargs):
        pytest.fail("certified cone decision used sampled polygons or snapped azimuth")
    from anygeometry import surfaces
    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbidden)
    monkeypatch.setattr(GeometryModel,"face_trim_loops_uv",forbidden)
    with experimental_trim_membership():
        assert model.face_contains_uv(face,(.5,.5))
        assert model.face_contains_uv(face,(0.,.5))
        assert not model.face_contains_uv(face,(-.02,.5))
        assert not model.face_contains_uv(face,(.5,1.2))
        d=MaterialDomain.from_model(model,face)
        assert d.contains_loop(d.boundaries[0],(.5,.5),1e-9)
        assert d._r4_cylinder_ordering() is None
        with pytest.raises(TrimMembershipRefusal,match="cone_ordering"):
            arrange_material(d,(),tolerance=1e-6)
        targets=[(4.5,sign*6.,1.),(7.5,-sign,1.),(3.,sign*4.,-4.),(14.,-sign,4.)]
        expected=[(4.5,sign*6.,1.),(7.5,0.,1.),(3.,sign*4.,0.),(10.,0.,2.)]
        batch=model.project_to_face_many(face,targets)
        for i,(query,p) in enumerate(zip(targets,expected)):
            world,uv,dist=model.project_to_face(face,query)
            np.testing.assert_array_equal(world,p)
            np.testing.assert_array_equal(batch[0][i],world)
            np.testing.assert_array_equal(batch[1][i],uv)
            assert batch[2][i]==dist==np.linalg.norm(np.asarray(query)-p)
        with pytest.raises(TrimMembershipRefusal,match="cone_projection"):
            model.project_to_face(face,(0.,0.,1.))


@pytest.mark.parametrize("kwargs",[dict(sweep=2*pi),dict(via=(4,3+1e-12))])
def test_unsupported_source_refuses_before_public_decisions(kwargs):
    model,face=frustum(**kwargs)
    with experimental_trim_membership():
        for call in (lambda:MaterialDomain.from_model(model,face),lambda:model.face_contains_uv(face,(.5,.5)),
                     lambda:model.project_to_face_many(face,[(1.,1.,1.)])):
            with pytest.raises(TrimMembershipRefusal,match="cone_source"):
                call()


def test_authored_inside_beyond_narrow_native_sweep_refuses():
    model,face=frustum(.25)
    curve=BezierPath(((7.5,0.,1.),(7.5,7.5,1.),(0.,15.,4.)))
    q=(7.03125,3.75,1.1875)
    with experimental_trim_membership():
        domain=MaterialDomain.from_model(model,face)
        for call in (lambda:domain.contains(curve,F(1,4),1e-9),
                     lambda:model.face_contains_uv(face,(1.9,.5)),
                     lambda:model.project_to_face(face,q), lambda:model.project_to_face_many(face,[q])):
            with pytest.raises(TrimMembershipRefusal,match="cone_native_extent"):
                call()
        assert model.face_contains_uv(face,(.5,.5))


def test_apex_face_is_a_typed_source_refusal():
    model=GeometryModel()
    a,b,c,tip=model.add_points([(5,0,0),(4,3,0),(0,5,0),(0,0,2)])
    edges=model.add_arc(a,b,c),model.add_line(c,tip),model.add_line(tip,a)
    face=model.add_face_from_loop(tuple(OrientedEdge(e,True) for e in edges),
                                  surface=Cone((0,0,0),(0,0,1),(1,0,0),5,0,2,0,pi/2))
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal,match="cone_source"):
        model.project_to_face(face,(0,0,2))


def test_station_chart_and_negative_height_preserve_signed_sides(monkeypatch):
    from anygeometry import surfaces
    def reject_snap(*args):
        pytest.fail("unexpected legacy angle snap")
    model,face=frustum(height=-2)
    monkeypatch.setattr(surfaces,"_angle_on_sweep",reject_snap)
    with experimental_trim_membership():
        domain=MaterialDomain.from_model(model,face)
        for sign in (-1,1):
            line=LinePath((7.5,sign*2.**-44,-1.),(7.5,sign*2.**-44,-2.))
            uv=domain.uv(line,0)
            assert sign*uv[0]>0 and uv[1]==.5
            assert domain.contains(line,0,2.**-55)==(sign>0)
        # Binary pi/2 ends just before the authored north ray. At zero geometric
        # slack a nearest-point query may not publish that outside-native endpoint.
        with pytest.raises(TrimMembershipRefusal,match="cone_native_extent"):
            model.project_to_face(face,(-1,7.5,-1))


def test_public_batch_preserves_uncertified_cone_frame_refusal():
    from math import cos, radians, sin
    from anygeometry import plan_intersections
    from anygeometry.generators import cone
    from anygeometry.r4_angular_patch import AngularPatchRefusal, experimental_angular_patch

    tilt = radians(10.)
    model = cone(.2, .6, 3., axis=(sin(tilt), 0., cos(tilt)), radial_direction=(0., 1., 0.),
                 circumferential_segments=8)
    faces = [face.id for face in model.faces.values() if isinstance(face.surface, Cone)]
    operands = [model.handle("face", face) for face in faces[:2]]
    with experimental_trim_membership(), experimental_angular_patch():
        with pytest.raises(AngularPatchRefusal) as caught:
            plan_intersections(model, operands, policy="connect")
    assert caught.value.reason == "uncertified_stored_frame"
    assert caught.value.entities == (min(faces[:2]),)


def test_projection_distance_extreme_finite_scales_and_output_range():
    import sys
    model, face = frustum()
    tiny = 2.**-600
    targets = [(1e200, 0., 1.), (7.5, -tiny, 1.)]
    with experimental_trim_membership():
        projected, _, distances = model.project_to_face_many(face, targets)
        np.testing.assert_array_equal(projected, [(10., 0., 2.), (7.5, 0., 1.)])
        assert tuple(distances) == (1e200, tiny)
        for target, expected in zip(targets, distances):
            assert model.project_to_face(face, target)[2] == expected
        failed = (sys.float_info.max, -sys.float_info.max, 0.)
        for query in (lambda: model.project_to_face(face, failed),
                      lambda: model.project_to_face_many(face, [targets[0], failed])):
            with pytest.raises(TrimMembershipRefusal, match="exceeds binary64 output range"):
                query()



@pytest.mark.parametrize("reverse", [False, True])
def test_cone_curve_face_resolves_close_roots_and_coincident_stations(reverse):
    from math import nextafter
    from anygeometry import query_intersection
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.tolerance import TolerancePolicy

    # The outward native sweep contains the exact authored end ruling at
    # this residual. Near tangency both carrier roots occur between samples.
    model, face = frustum(sweep=nextafter(pi/2, pi))
    r = 7.5
    below = nextafter(r, 0.)
    above = nextafter(r, 10.)
    specifications = [
        (((-.3, below, 1.), (.7, below, 1.)), "cross"),
        (((-.3, r, 1.), (.7, r, 1.)), "touch_point"),
        (((-.3, above, 1.), (.7, above, 1.)), "disjoint"),
        (((5., 3.75, .5), (7., 5.25, 1.5)), "contained"),
        (((4.75, 4.5, .5), (7.25, 4.5, 1.5)), "cross"),
        (((6., 4.5, .5), (6., 4.5, 1.5)), "cross"),
    ]
    edges = [model.add_line(*model.add_points(points[::-1] if reverse else points))
             for points, _ in specifications]
    model.set_document_settings(tolerance=TolerancePolicy(surface_residual=2.**-55,
                                                           relative_length=2.**-75))
    with experimental_angular_patch(), experimental_trim_membership():
        for edge, (_, kind) in zip(edges, specifications, strict=True):
            operands = model.handle("edge", edge), model.handle("face", face)
            hit = query_intersection(model, *operands)
            swapped = query_intersection(model, *operands[::-1])
            assert hit.kind.value == kind, hit.diagnostics
            assert hit.certificate is not None and hit.certificate.complete
            assert hit.certificate.algorithm == "r4_certified_line_cone_trim"
            assert swapped.kind is hit.kind and swapped.certificate == hit.certificate
            for first, second in zip(hit.components, swapped.components, strict=True):
                assert first.witnesses == second.witnesses
                assert first.first_parameter == second.second_parameter
                assert first.first_parameter_range == second.second_parameter_range
            if edge == edges[0]:
                point, = hit.components[0].witnesses
                assert 2.**-24 < point[0] < 2.**-22



@pytest.mark.parametrize("source", ["bezier", "arc", "nurbs", "elliptic", "rational_conic"])
def test_cone_curve_face_uses_the_authored_non_line_source_after_reload(source):
    from anygeometry import from_dict, query_intersection, to_dict
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.nurbs import NurbsCurve
    from anygeometry.rational_conic_span import RationalConicSpan

    model, face = frustum()
    axial_points = ((5., 4.5, 1.), (6., 4.5, 1.), (7., 4.5, 1.))
    center, radial, tangent = (6., 3.5, 1.), (1., 0., 0.), (0., 1., 0.)
    if source == "bezier":
        start, control, end = model.add_points(axial_points)
        edge = model.add_spline(start, (control,), end)
    elif source == "arc":
        edge = model.add_arc(*model.add_points(((7., 3.5, 1.), (6., 4.5, 1.), (5., 3.5, 1.))))
    else:
        if source == "nurbs":
            curve = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), axial_points, (1., 2., 1.))
        elif source == "elliptic":
            curve = EllipticArc(center, radial, tangent, 0., 2.4)
        else:
            curve = RationalConicSpan(center, radial, tangent, (0, 2))
        vertices = model.add_points([curve.evaluate(t) for t in (0., 1.)])
        edge = model.add_curve(*vertices, curve)
    model = from_dict(to_dict(model))
    with experimental_trim_membership():
        hit = query_intersection(model, model.handle("edge", edge), model.handle("face", face))
    assert hit.kind.value == "cross", hit.diagnostics
    assert hit.certificate is not None and hit.certificate.complete
    component, = hit.components
    assert component.witnesses[0] == pytest.approx((6., 4.5, 1.))



def test_cone_coincident_ruling_proves_the_section_in_the_local_native_extent():
    from anygeometry import query_intersection
    from anygeometry.tolerance import TolerancePolicy

    model, face = frustum()
    vertices = model.add_points(((5., 3.75, .5), (7., 5.25, 1.5)))
    edge = model.add_line(*vertices)
    model.set_document_settings(tolerance=TolerancePolicy(surface_residual=2.**-55,
                                                           relative_length=2.**-75))
    with experimental_trim_membership():
        hit = query_intersection(model, model.handle("edge", edge), model.handle("face", face))
    assert hit.kind.value == "contained", hit.diagnostics
    assert hit.certificate is not None and hit.certificate.complete



@pytest.mark.parametrize("support_kind", ["cylinder", "cone"])
def test_move_cap_control_preserves_exact_authored_support_and_rolls_back_off_carrier(support_kind):
    from anygeometry import GeometryError, from_dict, to_dict
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.tolerance import TolerancePolicy
    from test_r4_trim_membership import _sector

    model, face = (_sector if support_kind == "cylinder" else frustum)()
    edge = model.edges[model.faces[face].loop[0].edge]
    control = edge.curve.via_vertex
    support = model.faces[face].surface
    loop = model.faces[face].loop
    with experimental_angular_patch(), experimental_trim_membership():
        model.set_document_settings(tolerance=TolerancePolicy(surface_residual=2.**-55,
                                                               relative_length=2.**-75))
        model.move_point(control, 3., 4., 0.)
        assert tuple(model.vertex_position(control)) == (3., 4., 0.)
        assert model.faces[face].surface is support
        assert model.faces[face].loop == loop
        moved = to_dict(model)
        reloaded = from_dict(moved)
        assert reloaded.validate_topology() == ()
        assert type(reloaded.faces[face].surface) is type(support)
        assert reloaded.faces[face].loop == loop
        assert tuple(reloaded.vertex_position(control)) == (3., 4., 0.)
        with pytest.raises(GeometryError, match="without a valid evaluable surface"):
            model.move_point(control, 3., 4.125, 0.)
        assert to_dict(model) == moved
