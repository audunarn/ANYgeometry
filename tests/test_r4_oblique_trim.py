"""Oblique cylinder caps keep their analytic material decisions after reload."""

from fractions import Fraction as F
from dataclasses import replace
from math import atan2, pi, sqrt

import pytest

from anygeometry import (Cylinder, GeometryError, GeometryModel, apply_intersections, from_dict, plan_intersections,
                         query_intersection, to_dict)
from anygeometry import curved_intersections
from anygeometry.arrangement_geometry import LinePath
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import MaterialDomain, arrange_material
from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_generated_event import validate_event
from anygeometry.r4_support_events import R4SupportRefusal
from anygeometry.r4_trim_membership import (TrimMembershipRefusal, classify_point, experimental_trim_membership,
                                            oblique_trim_bound)
from anygeometry.rational_conic_span import RationalConicSpan


def _face(*, rational=False, reverse=False, two_slopes=False):
    model = GeometryModel()
    low = F(1,8) if two_slopes else F(0)
    slope = F(-1,1024) if two_slopes else F(0)
    a,b,c,d,e = model.add_points([(65,0,float(low+65*slope)),(39,52,float(low+39*slope)),
                                 (0,65,float(low)),(65,0,1+65/512),(0,65,1)])

    def curve(height, axial):
        args = (0,0,height),(65,0,axial),(0,65,0)
        return RationalConicSpan(*args,(0,1)) if rational else EllipticArc(*args,0,pi/2)

    base = model.add_curve(a,c,curve(low,65*slope)) if two_slopes else model.add_arc(a,b,c)
    cap_curve = curve(1,F(65,512))
    cap = model.add_curve(d,e,cap_curve)
    oriented = ((base,True),(model.add_line(c,e),True),(cap,False),(model.add_line(a,d),False))
    if reverse:
        oriented = tuple((edge,not forward) for edge,forward in reversed(oriented))
    start,sweep = (pi/2,-pi/2) if reverse else (0,pi/2)
    support = Cylinder((0,0,0),(0,0,1),(1,0,0),65,2,start,sweep)
    face = model.add_face_from_loop(tuple(OrientedEdge(*use) for use in oriented),surface=support)
    return model,face,cap_curve


@pytest.mark.parametrize("rational",[False,True])
@pytest.mark.parametrize("reverse",[False,True])
def test_oblique_finite_and_coincident_queries_follow_the_source_planes_after_reload(rational, reverse, monkeypatch):
    model,face,_ = _face(rational=rational,reverse=reverse,two_slopes=reverse)
    height = 1+39/512
    levels = (height-2.**-20,height,height+2.**-20)
    edges = [model.add_line(*model.add_points(((20,52,z),(60,52,z)))) for z in levels]
    ruling = model.add_line(*model.add_points(((39,52,.5),(39,52,1.5))))
    document = to_dict(model)
    model = from_dict(document)
    monkeypatch.setattr(curved_intersections,"_support_trim_loops",
                        lambda *_args: pytest.fail("bound oblique trim reached sampled membership"))
    with experimental_angular_patch(),experimental_trim_membership():
        domain = MaterialDomain.from_model(model,face)
        assert oblique_trim_bound(domain._r4_trim_certificate())
        for edge,z,expected,flags in zip(edges,levels,
                (IntersectionKind.CROSS,IntersectionKind.TOUCH_POINT,IntersectionKind.DISJOINT),
                ((True,True),(False,True),(False,False)),strict=True):
            operands = model.handle("edge",edge),model.handle("face",face)
            first = query_intersection(model,*operands)
            second = query_intersection(model,*operands[::-1])
            assert first.kind is second.kind is expected,first.diagnostics
            assert first.certificate==second.certificate and first.certificate.complete
            station = LinePath((39,52,z),(39,52,z+.125))
            for flag,want in zip((False,True),flags,strict=True):
                assert domain.contains(station,0,1e-9,boundary=flag) is want
            uv = domain.uv(station,0)
            assert domain.contains_loop(domain.boundaries[0],uv,1e-9) is flags[1]
            assert model.face_contains_uv(face,uv) is flags[1]
        operands = model.handle("edge",ruling),model.handle("face",face)
        first = query_intersection(model,*operands)
        second = query_intersection(model,*operands[::-1])
        assert first.kind is second.kind is IntersectionKind.OVERLAP_CURVE,first.diagnostics
        interval, = first.components
        swapped, = second.components
        assert interval.first_parameter_range==swapped.second_parameter_range
        assert (interval.first_parameter_range.start,interval.first_parameter_range.end)==(0,height-.5)
        assert interval.witnesses==((39.,52.,.5),(39.,52.,height))
        arranged = arrange_material(domain,(),tolerance=1e-8)
        cell, = arranged.cells
        assert len(cell.outer)==4 and not cell.holes
        if reverse:
            area = ((1-1/8)*pi/2+65*(1/512+1/1024))/pi
        else:
            area = (pi/2+65/512)/pi
        assert arranged.area==pytest.approx(area)
        assert arranged.orientation==1  # Loop and signed support both reverse.
    assert to_dict(model)==document


def test_oblique_band_uses_a_point_on_the_sloped_cap_beyond_the_same_ray_check():
    model,face,cap = _face(rational=True)
    tolerance = F(1,2**20)
    height = 1+F(39,512)
    z = height+tolerance+F(1,2**41)
    point = 39,52,z
    nearby = cap.exact_point(F(1,2)-F(1,2**36))
    assert z-height>tolerance
    assert sum((a-b)**2 for a,b in zip(nearby,point,strict=True))<tolerance**2
    with experimental_angular_patch(),experimental_trim_membership():
        certificate = MaterialDomain.from_model(model,face)._r4_trim_certificate()
        assert classify_point(certificate,point,tolerance).state=="Boundary"
        assert classify_point(certificate,point,0).state=="Exterior"


def test_oblique_projection_compares_the_finite_rulings_and_cap_stationary_points():
    model,face,_ = _face(rational=True)
    upper = 1+39/512
    with experimental_angular_patch(),experimental_trim_membership():
        inside,uv,distance = model.project_to_face(face,(78,104,.5))
        assert tuple(inside)==(39,52,.5)
        assert uv==pytest.approx((atan2(52,39)/(pi/2),.25)) and distance==65
        outside,uv,distance = model.project_to_face(face,(39,52,upper+.0625))
        x,y,z = outside
        assert x>39 and y<52
        assert x*x+y*y==pytest.approx(65**2) and z==pytest.approx(1+x/512)
        assert distance<.0625 and model.face_contains_uv(face,uv)


def test_coincident_arc_exits_material_exactly_where_it_crosses_the_oblique_cap():
    model,face,_ = _face()
    azimuth = atan2(52,39)
    arc = EllipticArc((0,0,1+39/512),(65,0,0),(0,65,0),0,1.5)
    edge = model.add_curve(*model.add_points(arc.evaluate((0,1))),arc)
    with experimental_angular_patch(),experimental_trim_membership():
        operands = model.handle("edge",edge),model.handle("face",face)
        direct = query_intersection(model,*operands)
        reverse = query_intersection(model,*operands[::-1])
    assert direct.kind is reverse.kind is IntersectionKind.OVERLAP_CURVE,direct.diagnostics
    component, = direct.components
    swapped, = reverse.components
    assert component.first_parameter_range==swapped.second_parameter_range
    assert (component.first_parameter_range.start,component.first_parameter_range.end)==pytest.approx((0,azimuth/1.5))
    assert component.witnesses[-1]==pytest.approx((39,52,1+39/512))


@pytest.mark.parametrize("rational,x",[(True,39),(True,40),(False,39)])
@pytest.mark.parametrize("reverse_sweep",[False,True])
def test_horizontal_section_binds_its_interior_oblique_port_on_reload(rational, x, reverse_sweep):
    model,side,cap = _face(rational=rational,reverse=reverse_sweep)
    height = 1+x/512
    plate = model.add_plate(model.add_points(((-80,-80,height),(80,-80,height),(80,80,height),(-80,80,height))))
    document = to_dict(model)
    model = from_dict(document)
    operands = model.handle("face",side),model.handle("face",plate)
    with experimental_angular_patch(),experimental_trim_membership():
        first = query_intersection(model,*operands)
        second = query_intersection(model,*operands[::-1])
        assert first.kind is second.kind is IntersectionKind.CROSS,first.diagnostics
        assert first.certificate==second.certificate and first.certificate.complete
        component, = first.components
        swapped, = second.components
        event = component.cap_event
        assert event==swapped.cap_event
        ruling,port = event.endpoints[::-1] if reverse_sweep else event.endpoints
        assert ruling.kind=="authored_ruling" and port.kind=="authored_oblique_cap"
        assert ruling.authored_vertex==(65,0,height)
        y = sqrt(65**2-x*x)
        assert component.witnesses[0 if reverse_sweep else 1]==pytest.approx((x,y,height))
        parameter = port.station_key[-1]
        if rational and x==39:
            assert parameter.lo==parameter.hi==F(1,2)
            assert cap.exact_point(parameter.lo)==port.authored_vertex
        else:
            assert 0<parameter.lo<parameter.hi<1
            assert tuple(cap.evaluate(float((parameter.lo+parameter.hi)/2)))==pytest.approx((x,y,height))
        trim = MaterialDomain.from_model(model,side)._r4_trim_certificate()
        validate_event(event,trim,event.curve,first.tolerance_used,lambda: None)
        reversed_event = event.reversed()
        validate_event(reversed_event,trim,reversed_event.curve,first.tolerance_used,lambda: None)
        forged = replace(event,endpoints=tuple(replace(end,station_key=("forged",)) if end is port else end
                                               for end in event.endpoints))
        with pytest.raises(R4SupportRefusal,match="live authored ports"):
            validate_event(forged,trim,forged.curve,first.tolerance_used,lambda: None)
        limited = query_intersection(model,*operands,qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert limited.kind is IntersectionKind.UNCLASSIFIED and not limited.components
        if not rational or x!=39:
            with pytest.raises(GeometryError,match="exact rational cap split station|representable exact authored ports") as refusal:
                plan_intersections(model,(side,plate),policy="connect")
            assert isinstance(refusal.value.__cause__,TrimMembershipRefusal)
    assert to_dict(model)==document


def test_split_oblique_cap_rebinds_its_common_section_vertex_after_reload():
    model,side,cap = _face(rational=True)
    edge, = [edge.id for edge in model.edges.values() if edge.curve==cap]
    vertex,pieces = model.split_edge(edge,F(1,2))
    height = 1+39/512
    plate = model.add_plate(model.add_points(((-80,-80,height),(80,-80,height),(80,80,height),(-80,80,height))))
    saved = to_dict(model)
    model = from_dict(saved)
    with experimental_angular_patch(),experimental_trim_membership():
        domain = MaterialDomain.from_model(model,side)
        trim = domain._r4_trim_certificate()
        assert tuple(piece.edge for piece in trim.cap_sources[1])==pieces
        assert tuple(model.vertex_position(vertex))==(39,52,height)
        result = query_intersection(model,model.handle("face",plate),model.handle("face",side))
        assert result.kind is IntersectionKind.CROSS,result.diagnostics
        component, = result.components
        _,end = component.cap_event.endpoints
        assert end.kind=="authored_oblique_vertex"
        assert end.station_key==("authored_oblique_vertex",side,vertex,F(height))
        assert end.authored_vertex==(39,52,height)
        assert len(arrange_material(domain,(),tolerance=1e-8).paths)==5
    assert to_dict(model)==saved


def test_zero_height_end_of_oblique_child_uses_its_shared_cap_vertex():
    model = GeometryModel()
    cap_height = 1+F(39,512)
    a,b,c = model.add_points(((65,0,float(cap_height)),(39,52,float(cap_height)),(65,0,1+65/512)))
    section = RationalConicSpan((0,0,cap_height),(65,0,0),(0,65,0),(0,F(1,2)))
    upper = RationalConicSpan((0,0,1),(65,0,F(65,512)),(0,65,0),(0,F(1,2)))
    lower_edge = model.add_curve(a,b,section)
    upper_edge = model.add_curve(c,b,upper)
    ruling = model.add_line(a,c)
    loop = (OrientedEdge(lower_edge,True),OrientedEdge(upper_edge,False),OrientedEdge(ruling,False))
    support = Cylinder((0,0,0),(0,0,1),(1,0,0),65,2,0,pi/2)
    face = model.add_face_from_loop(loop,surface=support)
    saved = to_dict(model)
    model = from_dict(saved)
    with experimental_angular_patch(),experimental_trim_membership():
        domain = MaterialDomain.from_model(model,face)
        trim = domain._r4_trim_certificate()
        assert classify_point(trim,(39,52,cap_height),1e-9).state=="Boundary"
        assert classify_point(trim,(60,25,cap_height+F(1,64)),1e-9).state=="Interior"
        assert classify_point(trim,(60,25,cap_height+F(1,16)),1e-9).state=="Exterior"
        arrangement = arrange_material(domain,(),tolerance=1e-8)
        cell, = arrangement.cells
        assert len(cell.outer)==3 and not cell.holes
        assert arrangement.area==pytest.approx((52-39*atan2(52,39))/(512*pi))
    assert to_dict(model)==saved


def _piecewise_loop(*, reverse=False, interior_contact=False):
    model = GeometryModel()
    height = 1+F(39,512)
    first = (height,F(0))
    second = (F(1),F(1,512))
    if interior_contact:
        first = (-F(39,512),F(1,512))
        second = (F(39,512),-F(1,512))
    base = RationalConicSpan((0,0,0),(65,0,0),(0,65,0),(0,1))
    upper = tuple(RationalConicSpan((0,0,offset),(65,0,65*slope),(0,65,0),interval)
                  for (offset,slope),interval in zip((first,second),((0,F(1,2)),(F(1,2),1)),strict=True))
    assert upper[0].exact_point(1)==upper[1].exact_point(0)
    points = (base.exact_point(0),base.exact_point(1),upper[1].exact_point(1),
              upper[0].exact_point(1),upper[0].exact_point(0))
    a,b,c,d,e = model.add_points(tuple(tuple(map(float,point)) for point in points))
    uses = ((model.add_curve(a,b,base),True),(model.add_line(b,c),True),
            (model.add_curve(d,c,upper[1]),False),(model.add_curve(e,d,upper[0]),False),
            (model.add_line(a,e),False))
    if reverse:
        uses = tuple((edge,not forward) for edge,forward in reversed(uses))
    support = Cylinder((0,0,0),(0,0,1),(1,0,0),65,2,0,pi/2)
    return model,support,tuple(OrientedEdge(*use) for use in uses),d


def _piecewise_child(*, reverse=False):
    model,support,loop,vertex = _piecewise_loop(reverse=reverse)
    return model,model.add_face_from_loop(loop,surface=support),vertex


@pytest.mark.parametrize("reverse",[False,True])
def test_piecewise_cap_join_is_continuous_and_has_no_interior_boundary_after_reload(reverse):
    model,face,vertex = _piecewise_child(reverse=reverse)
    height = 1+F(39,512)
    arc = EllipticArc((0,0,.5),(65,0,0),(0,65,0),.2,1.2)
    edge = model.add_curve(*model.add_points(arc.evaluate((0,1))),arc)
    saved = to_dict(model)
    model = from_dict(saved)
    assert not model.validate_topology()
    with experimental_angular_patch(),experimental_trim_membership():
        domain = MaterialDomain.from_model(model,face)
        trim = domain._r4_trim_certificate()
        assert len(trim.cells)==2 and len(trim.rulings)==2
        assert tuple(model.vertex_position(vertex))==(39,52,float(height))
        for x,y,cap in ((60,25,height),(39,52,height),(25,60,1+F(25,512))):
            for dz,state,flags in ((-F(1,64),"Interior",(True,True)),
                                   (0,"Boundary",(False,True)),(F(1,64),"Exterior",(False,False))):
                z = cap+dz
                point = (x,y,float(z))
                assert classify_point(trim,point,1e-9).state==state
                station = LinePath(point,(x,y,float(z+1)))
                assert tuple(domain.contains(station,0,1e-9,boundary=flag) for flag in (False,True))==flags
                assert model.face_contains_uv(face,domain.uv(station,0)) is flags[1]
        projected,_,distance = model.project_to_face(face,(78,104,.5))
        assert tuple(projected)==(39,52,.5) and distance==65
        projected,_,distance = model.project_to_face(face,(60,25,float(height)+.125))
        assert tuple(projected)==(60,25,float(height)) and distance==.125
        operands = model.handle("edge",edge),model.handle("face",face)
        direct = query_intersection(model,*operands)
        swapped = query_intersection(model,*operands[::-1])
        assert direct.kind is swapped.kind is IntersectionKind.CONTAINED,direct.diagnostics
        component, = direct.components
        assert component.first_parameter_range.start==0 and component.first_parameter_range.end==1
        arrangement = arrange_material(domain,(),tolerance=1e-8)
        cell, = arrangement.cells
        assert len(cell.outer)==5 and not cell.holes
        angle = atan2(52,39)
        assert arrangement.area==pytest.approx((float(height)*angle+pi/2-angle+13/512)/pi)
        assert arrangement.orientation==(-1 if reverse else 1)
    assert to_dict(model)==saved


def test_piecewise_cap_section_uses_the_piece_at_the_finite_root():
    model,side,_ = _piecewise_child()
    height = 1+25/512
    plate = model.add_plate(model.add_points(((-80,-80,height),(80,-80,height),(80,80,height),(-80,80,height))))
    saved = to_dict(model)
    model = from_dict(saved)
    operands = model.handle("face",side),model.handle("face",plate)
    with experimental_angular_patch(),experimental_trim_membership():
        direct = query_intersection(model,*operands)
        reverse = query_intersection(model,*operands[::-1])
        assert direct.kind is reverse.kind is IntersectionKind.CROSS,direct.diagnostics
        component, = direct.components
        event = component.cap_event
        ruling,port = event.endpoints
        assert ruling.kind=="authored_ruling" and ruling.authored_vertex==(65,0,height)
        assert port.kind=="authored_oblique_cap" and port.authored_vertex==(25,60,height)
        trim = MaterialDomain.from_model(model,side)._r4_trim_certificate()
        assert port.station_key[2]==trim.cap_sources[1][1].edge
        assert port.station_key[-1].lo==port.station_key[-1].hi==F(1,3)
        validate_event(event,trim,event.curve,direct.tolerance_used,lambda: None)
    assert to_dict(model)==saved


def test_piecewise_cap_contact_inside_the_wedge_refuses():
    from anygeometry.r4_oblique_trim import certificate_for_loop

    model,support,loop,_ = _piecewise_loop(interior_contact=True)
    with experimental_angular_patch(),experimental_trim_membership():
        with pytest.raises(TrimMembershipRefusal,match="cap profiles meet at an interior join"):
            certificate_for_loop(model,1,support,loop)


@pytest.mark.parametrize("reverse",[False,True])
def test_oblique_junction_preserves_one_exact_section_and_both_children_after_reload(reverse):
    model,side,_ = _face(rational=True,reverse=reverse)
    height = 1+F(39,512)
    plate = model.add_plate(model.add_points(((-80,-80,height),(80,-80,height),(80,80,height),(-80,80,height))))
    original = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        source = MaterialDomain.from_model(model,side)
        source_area = arrange_material(source,(),tolerance=1e-8).area
        operands = (plate,side) if reverse else (side,plate)
        plan = plan_intersections(model,operands,policy="connect")
        assert to_dict(model)==original
        cylinder, = [item for item in plan.arrangements if item.face_id==side]
        assert sorted(len(cell.outer) for cell in cylinder.cells)==[3,5]
        assert cylinder.area==pytest.approx(source_area)
        applied = apply_intersections(model,plan,policy="connect")
        saved = to_dict(model)
        model = from_dict(saved)
        assert to_dict(model)==saved and not model.validate_topology()
        children = {ref.id for ref in model.resolve_ref(EntityRef("face",side))}
        planes = {ref.id for ref in model.resolve_ref(EntityRef("face",plate))}
        assert sorted(len(model.faces[child].loop) for child in children)==[3,5]
        worlds = {(F(65),F(0),height),(F(39),F(52),height)}
        joint, = [model.edges[handle.id] for handle in applied.joint_edges
                  if {tuple(map(F,model.vertex_position(v))) for v in
                      (model.edges[handle.id].start,model.edges[handle.id].end)}==worlds]
        assert type(joint.curve) is RationalConicSpan and joint.start!=joint.end
        assert {joint.curve.exact_point(t) for t in (0,1)}==worlds
        incident = set(model.faces_using_edge(joint.id))
        assert incident & children==children and len(incident & planes)==2
        assert incident <= children|planes
        domains = [MaterialDomain.from_model(model,child) for child in children]
        assert all(oblique_trim_bound(domain._r4_trim_certificate()) for domain in domains)
        assert sum(arrange_material(domain,(),tolerance=1e-8).area for domain in domains)==pytest.approx(source_area)


def test_oblique_junction_splits_a_rational_cap_without_rounding_its_parameter():
    model,side,_ = _piecewise_child()
    height = 1+F(25,512)
    plate = model.add_plate(model.add_points(((-80,-80,height),(80,-80,height),(80,80,height),(-80,80,height))))
    with experimental_angular_patch(),experimental_trim_membership():
        plan = plan_intersections(model,(side,plate),policy="connect")
        apply_intersections(model,plan,policy="connect")
        model = from_dict(to_dict(model))
        assert not model.validate_topology()
        children = {ref.id for ref in model.resolve_ref(EntityRef("face",side))}
        caps = [edge for edge in model.edges.values() if type(edge.curve) is RationalConicSpan
                and edge.curve.radial[2]==F(65,512)]
        assert len(children)==2 and len(caps)==2
        assert {edge.curve.domain for edge in caps}=={(F(1,2),F(2,3)),(F(2,3),F(1))}
        first,second = sorted(caps,key=lambda edge:edge.curve.domain)
        assert first.end==second.start
        assert tuple(model.vertex_position(first.end))==(25,60,float(height))


def test_oblique_apply_rechecks_the_live_partition_before_mutating():
    from anygeometry.batch_intersections import _plan_content

    model,side,_ = _face(rational=True)
    height = 1+39/512
    plate = model.add_plate(model.add_points(((-80,-80,height),(80,-80,height),(80,80,height),(-80,80,height))))
    original = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        plan = plan_intersections(model,(side,plate),policy="connect")
        forged = replace(plan,arrangements=tuple(replace(item,cells=item.cells[:1]) if item.face_id==side else item
                                                for item in plan.arrangements))
        forged = replace(forged,content_checksum=_plan_content(forged))
        with pytest.raises(GeometryError,match="oblique arrangement differs from its exact source loop"):
            apply_intersections(model,forged,policy="connect")
    assert to_dict(model)==original
