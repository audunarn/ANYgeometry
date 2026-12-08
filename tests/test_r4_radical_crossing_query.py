from dataclasses import replace
from decimal import Decimal, localcontext

import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, from_dict, intersect_faces, plan_imprint, plan_intersections, query_intersection, to_dict
from anygeometry import material_arrangement, surfaces
from anygeometry.entities import OrientedEdge
from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy, IntersectionQuality
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_radical_crossing import QUERY_ALGORITHM
from anygeometry.r4_trim_membership import OrthogonalCylinderTrim, certificate_for, experimental_trim_membership
from anygeometry.tolerance import TolerancePolicy


def fixture(shape, *, right_height=.75):
    broad = shape in ("both","hole","notch")
    radius = 65 if broad else 5
    separation = 6+2**-40 if shape=="near" else radius
    model = GeometryModel(tolerance=TolerancePolicy(length=2.**-34,relative_length=2.**-55))
    faces = []

    def loop(world,arc,low,high):
        a,b,c,d,e,f = model.add_points(world(point,z) for z in (low,high) for point in arc)
        edges = (model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(f,e,d),model.add_line(d,a))
        return tuple(OrientedEdge(edge,True) for edge in edges)

    def notch(world):
        outer,inner,wall = (65,0),(39,52),(16,63)
        points = ((outer,0),(wall,0),(wall,.8125),(inner,.8125),
                  (inner,.9375),(wall,.9375),(wall,1),(outer,1))
        ids = model.add_points(world(point,z) for point,z in points)
        edges = []
        for i,(point,z) in enumerate(points):
            j = (i+1)%len(points)
            if z!=points[j][1]:
                edge = model.add_line(ids[i],ids[j])
            else:
                via = (60,25) if outer in (point,points[j][0]) else (33,56)
                edge = model.add_arc(ids[i],model.add_point(*world(via,z)),ids[j])
            edges.append(OrientedEdge(edge,True))
        return tuple(edges)

    for origin,z,sense in ((0,0,1),(separation,right_height,-1)):
        def world(point,height):
            return origin+sense*point[0],point[1],height

        if shape=="both":
            arc,angles = ((16,-63),(65,0),(16,63)),(-1.45,2.9)
        elif broad:
            arc,angles = ((65,0),(33,56),(16,63)),((-.1,1.7) if sense==1 else (-1.6,1.7))
        else:
            arc = ((5,0),(4,3),(3,4)) if shape in ("disjoint","near") else ((5,0),(3,4),(0,5))
            angles = (-.25,2.) if sense==1 else (-1.75,2.)
        support = Cylinder((origin,0,z),(0,0,1),(sense,0,0),radius,1,*angles)
        boundary = notch(world) if shape=="notch" and sense==1 else loop(world,arc,z,z+1)
        face = model.add_face_from_loop(boundary,surface=support)
        if shape=="hole" and sense==1:
            hole = loop(world,((39,52),(33,56),(25,60)),.8125,.9375)
            with model.transaction():
                model._put_entity("face",replace(model.faces[face],holes=(tuple(
                    OrientedEdge(use.edge,False) for use in reversed(hole)),)))
        model.add_sheet((face,))
        faces.append(model.handle("face",face))
    return model,tuple(faces),radius


@pytest.mark.parametrize("shape,result_sections",[
    ("quarter",[(1,(.75,1.))]),
    ("both",[(-1,(.75,1.)),(1,(.75,1.))]),
    ("hole",[(1,(.75,.8125)),(1,(.9375,1.))]),
    ("notch",[(1,(.75,.8125)),(1,(.9375,1.))]),
])
def test_radical_generator_reports_bounded_native_chart_without_persistent_edit(shape,result_sections,monkeypatch):
    model,faces,radius = fixture(shape)
    before = to_dict(model)

    def forbid_snap(*_args):
        pytest.fail("radical crossing reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        if shape=="notch":
            assert type(certificate_for(model,faces[0].id,material_holes=True)) is OrthogonalCylinderTrim
        forward = query_intersection(model,*faces)
        reverse = query_intersection(model,*faces[::-1])
        assert forward.kind is reverse.kind is IntersectionKind.CROSS
        assert len(forward.components)==len(reverse.components)==len(result_sections)
        for item,back,(side,heights) in zip(forward.components,reverse.components,result_sections,strict=True):
            assert item.quality is IntersectionQuality.VERIFIED_APPROXIMATE and item.analytic_curve is None
            assert item.certificate.algorithm==QUERY_ALGORITHM and item.certificate.complete
            assert 0.<item.certificate.max_enclosure_width<=item.certificate.tolerance
            assert item.witnesses==back.witnesses
            assert item.first_parameter_path==back.second_parameter_path
            assert item.second_parameter_path==back.first_parameter_path
            assert tuple(point[2] for point in item.witnesses)==heights
            with localcontext() as context:
                context.prec = 75
                true_y = side*Decimal(radius)*Decimal(3).sqrt()/2
                for point in item.witnesses:
                    assert point[0]==radius/2
                    assert abs(Decimal(point[1])-true_y)<=Decimal(item.certificate.max_enclosure_width)/2
        for operands in (faces,faces[::-1]):
            with pytest.raises(GeometryError,match="exact rational stations"):
                plan_intersections(model,operands,policy="connect")
        for mutation in ("connect","imprint","reuse_existing"):
            with pytest.raises(GeometryError,match="exact rational stations"):
                plan_imprint(model,forward,policy=mutation)
        with pytest.raises(GeometryError,match="exact rational stations"):
            intersect_faces(model,faces[0].id,faces[1].id,policy="imprint")
        assert to_dict(model)==before


@pytest.mark.parametrize("map_kind",["copy","reload","different","runtime_changed"])
def test_radical_report_authenticates_native_chart(map_kind,monkeypatch):
    model,faces,_ = fixture("quarter")
    face_id = faces[0].id
    with experimental_angular_patch(),experimental_trim_membership():
        baseline = query_intersection(model,*faces)
        assert baseline.kind is IntersectionKind.CROSS
    support = model.faces[face_id].surface
    if map_kind=="different":
        chart = replace(support,start_angle=support.start_angle+.01)
    else:
        chart = support if map_kind=="reload" else replace(support)
    if map_kind=="runtime_changed":
        object.__setattr__(chart,"_circumferential",-chart.circumferential_direction)
    model.set_face_parameterization(face_id,chart)
    if map_kind=="reload":
        model = from_dict(to_dict(model))
        faces = tuple(model.handle("face",handle.id) for handle in faces)
    assert model.faces[face_id].parameterization is not model.faces[face_id].surface
    before = to_dict(model)

    def forbid_snap(*_args):
        pytest.fail("radical chart admission reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        forward = query_intersection(model,*faces)
        reverse = query_intersection(model,*faces[::-1])
        if map_kind in ("copy","reload"):
            assert forward.kind is reverse.kind is IntersectionKind.CROSS
            assert forward.certificate==baseline.certificate
            component, = forward.components
            expected, = baseline.components
            swapped, = reverse.components
            assert component.witnesses==expected.witnesses==swapped.witnesses
            assert component.first_parameter_path==expected.first_parameter_path==swapped.second_parameter_path
            assert component.second_parameter_path==expected.second_parameter_path==swapped.first_parameter_path
            assert component.analytic_curve is None
        else:
            assert forward.kind is reverse.kind is IntersectionKind.UNCLASSIFIED
            assert forward.diagnostics==reverse.diagnostics
            assert any("no single bound native chart" in item for item in forward.diagnostics)
        with pytest.raises(GeometryError,match="exact rational stations"):
            plan_intersections(model,faces,policy="connect")
        with pytest.raises(GeometryError,match="exact rational stations"):
            plan_imprint(model,forward,policy="imprint")
    assert to_dict(model)==before


def test_radical_query_point_and_component_limit():
    model,faces,_ = fixture("quarter",right_height=1.)
    before = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        result = query_intersection(model,*faces)
        assert result.kind is IntersectionKind.TOUCH_POINT
        point, = result.components
        assert point.witnesses[0][2]==1 and point.quality is IntersectionQuality.VERIFIED_APPROXIMATE
        assert point.first_parameter and point.second_parameter
        scarce = query_intersection(model,*faces,qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert scarce.kind is IntersectionKind.UNCLASSIFIED and "predicate budget" in scarce.diagnostics[0]
        assert to_dict(model)==before
    model,faces,_ = fixture("both")
    with experimental_angular_patch(),experimental_trim_membership():
        limit = query_intersection(model,*faces,qualification=IntersectionQualificationPolicy(max_components=1))
        assert limit.kind is IntersectionKind.UNCLASSIFIED and not limit.components
        assert "component budget" in limit.diagnostics[0]


@pytest.mark.parametrize("shape",["disjoint","near"])
def test_radical_clearance_distinguishes_exact_disjoint_from_ambiguous_margin(shape):
    model,faces,_ = fixture(shape)
    before = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        result = query_intersection(model,*faces)
        if shape=="disjoint":
            assert result.kind is IntersectionKind.DISJOINT
            plan = plan_intersections(model,faces,policy="connect")
            assert not plan.coincident_contacts and not plan.arrangements
        else:
            assert result.kind is IntersectionKind.UNCLASSIFIED and "angular tolerance band" in result.diagnostics[0]
            with pytest.raises(GeometryError,match="angular tolerance band"):
                plan_intersections(model,faces,policy="connect")
        assert to_dict(model)==before
