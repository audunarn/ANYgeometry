"""Source-replayed durable cone/cylinder graph edges."""

from copy import deepcopy
from dataclasses import replace
from math import acos, atan2, sqrt

import pytest

from anygeometry import Cone,Cylinder,GeometryError,GeometryModel,from_dict,to_dict
from anygeometry.entities import OrientedEdge
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_cone_interior import cone_interior_provenance
from anygeometry.r4_cone_support import certified_parallel_section
from anygeometry.serialization import _checksum,required_version
from anygeometry.tolerance import TolerancePolicy


_LENGTH=2.**-34


def _face(model, surface, *uses):
    return model.add_face_from_loop(tuple(OrientedEdge(edge,direction) for edge,direction in uses),
                                    surface=surface)


def _applied_cone_partition(height, *, reverse_edge=False):
    model=GeometryModel(tolerance=TolerancePolicy(length=_LENGTH,relative_length=2.**-55))
    cone=Cone((0,0,0),(0,0,1),(1,0,0),65,130,height,0,atan2(25,60))
    cylinder=Cylinder((20,0,0),(0,0,1),(1,0,0),77.5,height,-atan2(3,4),2*atan2(3,4))
    with experimental_angular_patch():
        curve,=certified_parallel_section(cone,cylinder,_LENGTH,lambda:None).curves
    p,q=model.add_points(curve.evaluate([0.,1.]))
    trace=(model.add_curve(q,p,curve.subcurve(1.,0.)) if reverse_edge else model.add_curve(p,q,curve))
    a,b,c,d,e,f=model.add_points([(k*x,k*y,z) for k,z in ((1,0),(2,height)) for x,y in ((65,0),(63,16),(60,25))])
    bottom,top=model.add_arc(a,b,c),model.add_arc(d,e,f)
    lower=_face(model,cone,(bottom,True),(model.add_line(c,q),True),(trace,reverse_edge),(model.add_line(p,a),True))
    upper=_face(model,cone,(trace,not reverse_edge),(model.add_line(q,f),True),(top,False),(model.add_line(d,p),True))
    a,b,c,d,e,f=model.add_points([(20+x,y,z) for z in (0,height) for x,y in ((62.,-46.5),(77.5,0),(62.,46.5))])
    face=_face(model,cylinder,(model.add_arc(a,b,c),True),(model.add_line(c,f),True),
              (model.add_arc(d,e,f),False),(model.add_line(d,a),True))
    proof=cone_interior_provenance(model,trace,face,(lower,upper),(bottom,top),_LENGTH,lambda:None)
    return model,trace,face,proof


@pytest.mark.parametrize("height",[-2.,2.])
def test_interior_graph_reloads_one_edge_with_both_boundary_cells_and_cylinder_owner(height):
    model,edge,owner,proof=_applied_cone_partition(height)
    record=model.add_interior_edge(edge,(owner,),proof)
    original=to_dict(model)
    assert original["version"]==required_version(original)==13
    loaded=from_dict(original)
    assert to_dict(loaded)["checksum"]==original["checksum"]
    assert loaded.interior_edges[edge]==record
    assert loaded.interior_edges_for_face(owner)==(edge,)
    assert tuple(sorted(loaded.faces_using_edge(edge)))==proof.cone_faces
    assert record.vertex_ids[0]!=record.vertex_ids[1]
    assert record.endpoint_station_keys[0]!=record.endpoint_station_keys[1]


def test_interior_graph_rejects_source_identity_changes_and_version_downgrade():
    model,edge,owner,proof=_applied_cone_partition(2.)
    before=to_dict(model)["checksum"]
    with pytest.raises(GeometryError,match="root identities changed"):
        model.add_interior_edge(edge,(owner,),replace(proof,endpoint_keys=proof.endpoint_keys[::-1]))
    assert to_dict(model)["checksum"]==before
    model.add_interior_edge(edge,(owner,),proof)
    document=to_dict(model)
    bad=deepcopy(document)
    bad["version"]=12
    bad["checksum"]=_checksum(bad)
    with pytest.raises(GeometryError,match="exceeds the document version"):
        from_dict(bad)
    bad=deepcopy(document)
    bad["interior_edges"][0]["provenance"]["cap_edges"].reverse()
    bad["checksum"]=_checksum(bad)
    with pytest.raises(GeometryError,match="source topology"):
        from_dict(bad)


def _public_pair_from_supports(cone,cylinder,cone_points,cylinder_points):
    model = GeometryModel(tolerance=TolerancePolicy(length=_LENGTH, relative_length=2.**-55))

    def patch(surface, rows):
        a,b,c,d,e,f = model.add_points(rows)
        return _face(model,surface,(model.add_arc(a,b,c),True),(model.add_line(c,f),True),
                     (model.add_arc(d,e,f),False),(model.add_line(d,a),True))

    first = patch(cone,cone_points)
    last = patch(cylinder,cylinder_points)
    model.add_sheet((first,),name="Cone")
    model.add_sheet((last,),name="Cylinder")
    return model,first,last


def _public_pair():
    cone = Cone((0,0,0),(0,0,1),(1,0,0),65,130,2,0,atan2(25,60))
    cylinder = Cylinder((20,0,0),(0,0,1),(1,0,0),77.5,2,-atan2(3,4),2*atan2(3,4))
    cone_points = [(k*x,k*y,z) for k,z in ((1,0),(2,2)) for x,y in ((65,0),(63,16),(60,25))]
    cylinder_points = [(20+x,y,z) for z in (0,2) for x,y in ((62.,-46.5),(77.5,0),(62.,46.5))]
    return _public_pair_from_supports(cone,cylinder,cone_points,cylinder_points)


@pytest.mark.parametrize("reverse",[False,True])
def test_public_cone_partition_binds_and_reloads_same_joint(reverse):
    from anygeometry import apply_intersections,plan_intersections
    from anygeometry.definition_binding import definition_checksum
    from anygeometry.joint_edges import query_joint_edge
    from anygeometry.r4_trim_membership import experimental_trim_membership

    model,cone,cylinder = _public_pair()
    pair = (model.handle("face",cone),model.handle("face",cylinder))
    cylinder_boundary = definition_checksum(model.faces[cylinder])
    with experimental_angular_patch(),experimental_trim_membership():
        before = to_dict(model)["checksum"]
        plan = plan_intersections(model,pair[::-1] if reverse else pair,policy="connect")
        assert to_dict(model)["checksum"] == before
        arrangement, = plan.arrangements
        assert arrangement.face_id == cone and len(arrangement.cells) == 2
        application = apply_intersections(model,plan,policy="connect")
        handle, = application.joint_edges
        assert definition_checksum(model.faces[cylinder]) == cylinder_boundary
        assert model.interior_edges_for_face(cylinder) == (handle.id,)
        record = model.interior_edges[handle.id]
        assert tuple(sorted(model.faces_using_edge(handle.id))) == record.provenance.cone_faces
        assert record.vertex_ids[0] != record.vertex_ids[1]
        assert record.endpoint_station_keys[0] != record.endpoint_station_keys[1]
        joint = query_joint_edge(model,handle.id)
        assert joint.declared and len(joint.sheets) == 2
        assert model.validate_topology() == ()
        document = to_dict(model)
        loaded = from_dict(document)
        assert loaded.interior_edges[handle.id] == record
        assert to_dict(loaded)["checksum"] == document["checksum"]
        assert apply_intersections(model,plan,policy="connect").reused



def test_reloaded_cone_cells_use_graph_membership_and_reuse_existing_joint():
    from anygeometry import apply_intersections,plan_intersections,query_intersection
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_trim_membership import classify_point,classify_station,experimental_trim_membership

    model,cone,cylinder = _public_pair()
    pair = (model.handle("face",cone),model.handle("face",cylinder))
    with experimental_angular_patch(),experimental_trim_membership():
        plan = plan_intersections(model,pair,policy="connect")
        handle, = apply_intersections(model,plan,policy="connect").joint_edges
        model = from_dict(to_dict(model))
        before = to_dict(model)["checksum"],model.id_state(),model.revision
        record = model.interior_edges[handle.id]
        curve = model.edges[handle.id].curve
        certs = tuple(MaterialDomain.from_model(model,face)._r4_trim_certificate()
                      for face in record.provenance.cone_faces)
        by_height = sorted(certs,key=lambda cert:cert.cap_index)
        for i, station in enumerate((.2,.8)):
            expected = tuple("Interior" if j == i else "Exterior" for j in range(2))
            assert tuple(classify_point(cert,cert.support.evaluate(.5,station),_LENGTH).state
                         for cert in by_height) == expected
            assert tuple(model.face_contains_uv(cert.face_id,(.5,station))
                         for cert in by_height) == tuple(state == "Interior" for state in expected)
            cert = by_height[i]
            point = cert.support.evaluate(.5,station)
            projected, _, distance = model.project_to_face(cert.face_id,point)
            assert distance < _LENGTH and projected == pytest.approx(point,abs=_LENGTH,rel=0)
            other = by_height[1-i]
            projected, _, distance = model.project_to_face(other.face_id,point)
            assert distance > _LENGTH
            assert classify_point(other,projected,_LENGTH).state == "Boundary"

        for cert in by_height:
            for parameter in (0.,.5,1.):
                assert classify_station(cert,curve,parameter,_LENGTH).state == "Boundary"
            for vertex in record.vertex_ids:
                assert classify_point(cert,model.vertex_position(vertex),_LENGTH).state == "Boundary"
        graph_point = curve.evaluate(.5)
        for direction in (-1,1):
            # Probe both sides of the same graph at adjacent cells.
            offset = graph_point.copy()
            offset[2] += direction*_LENGTH/4
            assert tuple(classify_point(cert,offset,_LENGTH).state for cert in by_height) == ("Boundary","Boundary")
            offset[2] += direction*8*_LENGTH
            expected = ("Interior","Exterior") if direction == -1 else ("Exterior","Interior")
            assert tuple(classify_point(cert,offset,_LENGTH).state for cert in by_height) == expected

        pair = tuple(model.handle("sheet",sheet) for sheet in sorted(model.sheets))
        for intent in ("connect","reuse_existing"):
            pending = plan_intersections(model,pair,policy=intent)
            assert not pending.arrangements
            assert pending.existing_cap_edges == (handle.id,)
            outcome = apply_intersections(model,pending,policy=intent)
            assert outcome.reused and tuple(edge.id for edge in outcome.joint_edges) == (handle.id,)
            assert model.interior_edges[handle.id] == record
            assert (to_dict(model)["checksum"],model.id_state(),model.revision) == before

        vertices = model.add_points(((1.25*63,1.25*16,.5),(1.75*63,1.75*16,1.5)))
        radius = 20*63/65+sqrt(77.5**2-(20*16/65)**2)
        event = (radius-65)/32.5-.5
        for reverse in (False,True):
            edge = model.add_line(*(vertices[::-1] if reverse else vertices))
            order = by_height[::-1] if reverse else by_height
            split = 1-event if reverse else event
            for cert,expected in zip(order,((0.,split),(split,1.)),strict=True):
                face, source = model.handle("face",cert.face_id),model.handle("edge",edge)
                hit = query_intersection(model,source,face)
                assert hit.kind.value == "overlap_curve",hit.diagnostics
                component, = hit.components
                domain = component.first_parameter_range
                assert (domain.start,domain.end) == pytest.approx(expected,abs=1e-13,rel=0)

        # This cap carrier is a rational arc on the support. Its circle has
        # one transverse crossing of the retained cylinder within the sector.
        via = model.add_points(tuple((95*x/64,95*y/64,31/32) for x,y in ((65,0),(63,16),(60,25))))
        edge = model.add_arc(*via)
        radius = 95*65/64
        event = acos((radius**2+20**2-77.5**2)/(40*radius))/atan2(25,60)
        for cert,expected in zip(by_height,((0.,event),(event,1.)),strict=True):
            hit = query_intersection(model,model.handle("edge",edge),model.handle("face",cert.face_id))
            assert hit.kind.value == "overlap_curve",hit.diagnostics
            component, = hit.components
            domain = component.first_parameter_range
            assert (domain.start,domain.end) == pytest.approx(expected,abs=1e-13,rel=0)



def _graph_children(cone,cylinder,caps,sector):
    from anygeometry import apply_intersections,plan_intersections
    from anygeometry.r4_trim_membership import certificate_for

    model, first, last = _public_pair_from_supports(cone,cylinder,caps,sector)
    pair = (model.handle("face",first),model.handle("face",last))
    plan = plan_intersections(model,pair,policy="connect")
    handle, = apply_intersections(model,plan,policy="connect").joint_edges
    model = from_dict(to_dict(model))
    proof = model.interior_edges[handle.id].provenance
    children = sorted((certificate_for(model,face) for face in proof.cone_faces),key=lambda cell:cell.cap_index)
    return model,tuple(model.handle("face",cell.face_id) for cell in children)


def test_graph_tangency_is_isolated_on_one_child_and_contained_on_the_other():
    from anygeometry import query_intersection
    from anygeometry.r4_trim_membership import experimental_trim_membership

    angle, opening = atan2(25,60),atan2(3,4)
    cone = Cone((0,0,0),(0,0,1),(1,0,0),65,130,2,-angle,2*angle)
    cylinder = Cylinder((20,0,0),(0,0,1),(1,0,0),77.5,2,-opening,2*opening)
    rays = ((60,-25),(65,0),(60,25))
    caps = [(x*k,y*k,z) for k,z in ((1,0),(2,2)) for x,y in rays]
    sector = [(20+x,y,z) for z in (0,2) for x,y in ((62.,-46.5),(77.5,0),(62.,46.5))]
    with experimental_angular_patch(),experimental_trim_membership():
        model,(lower,upper) = _graph_children(cone,cylinder,caps,sector)
        edge = model.handle("edge",model.add_arc(*model.add_points([(x*1.5,y*1.5,1.) for x,y in rays])))
        touch = query_intersection(model,edge,lower)
        assert touch.kind.value == "touch_point",touch.diagnostics
        component, = touch.components
        assert component.first_parameter == (.5,)
        assert component.witnesses == ((97.5,0.,1.),)
        contained = query_intersection(model,edge,upper)
        assert contained.kind.value == "contained",contained.diagnostics


def test_graph_clipping_keeps_unselected_quadratic_root_inside_same_component():
    from anygeometry import query_intersection
    from anygeometry.predicates import IntersectionQualificationPolicy
    from anygeometry.r4_trim_membership import experimental_trim_membership

    angle, opening = atan2(25,60),atan2(4,3)
    cone = Cone((0,0,0),(0,0,1),(1,0,0),32.5,195,5,0,angle)
    cylinder = Cylinder((104,0,0),(0,0,1),(-1,0,0),60,5,-opening,2*opening)
    caps = [(x*k,y*k,z) for k,z in ((.5,0),(3,5)) for x,y in ((65,0),(63,16),(60,25))]
    sector = [(104+x,y,z) for z in (0,5) for x,y in ((-36,48),(-60,0),(-36,-48))]
    with experimental_angular_patch(),experimental_trim_membership():
        model,(lower,upper) = _graph_children(cone,cylinder,caps,sector)
        edge = model.handle("edge",model.add_line(*model.add_points(((.625*63,.625*16,.25),(2.75*63,2.75*16,4.5)))))
        center_projection = 104*63/65
        separation = sqrt(60**2-(104*16/65)**2)
        stations = tuple(((radius-32.5)/32.5-.25)/4.25
                         for radius in (center_projection-separation,center_projection+separation))
        assert 0 < stations[0] < stations[1] < 1
        before = to_dict(model)["checksum"]
        for face,expected in zip((lower,upper),((0.,stations[0]),(stations[0],1.)),strict=True):
            result = query_intersection(model,edge,face)
            assert result.kind.value == "overlap_curve",result.diagnostics
            component, = result.components
            interval = component.first_parameter_range
            assert (interval.start,interval.end) == pytest.approx(expected,abs=1e-13,rel=0)
            limited = query_intersection(model,edge,face,qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
            assert limited.kind.value == "unclassified" and not limited.components
            assert any("root budget is exhausted" in detail for detail in limited.diagnostics)
        assert to_dict(model)["checksum"] == before


@pytest.mark.parametrize("height",[-2.,2.])
def test_cone_graph_projection_finds_off_ray_stationary_point_on_reloaded_cell(height):
    from anygeometry.r4_cone_trim import project
    from anygeometry.r4_trim_membership import certificate_for,experimental_trim_membership

    model,edge,owner,proof = _applied_cone_partition(height)
    model.add_interior_edge(edge,(owner,),proof)
    sign = 1 if height > 0 else -1
    target = (78.75,20.,sign*.5)
    reference = (93.36497645246494,24.976593645436626,sign*.9737867092787095)
    with experimental_angular_patch(),experimental_trim_membership():
        model = from_dict(to_dict(model))
        cert, = (cell for face in proof.cone_faces if
                 (cell:=certificate_for(model,face)).cap_index == int(height>0))
        before = to_dict(model)["checksum"]
        projected,uv,distance = model.project_to_face(cert.face_id,target)
        assert projected == pytest.approx(reference,abs=2e-13,rel=0)
        assert distance**2 == pytest.approx(238.58849486379395,abs=2e-10,rel=0)
        assert model.face_point(cert.face_id,*uv) == pytest.approx(reference,abs=2e-13,rel=0)
        assert project(cert,target,1.,incidence=True) is None
        assert project(cert,target,20.,incidence=True)[0] == pytest.approx(reference,abs=2e-13,rel=0)
        assert to_dict(model)["checksum"] == before



def test_graph_projection_compares_finite_cap_graph_end_and_rulings_in_authored_frame():
    from anygeometry.r4_trim_membership import experimental_trim_membership

    def world(point):
        x,y,z = point
        return z+10,x+20,y+30

    axis, radial = (1,0,0),(0,1,0)
    angle = atan2(3,4)
    cone = Cone(world((0,0,0)),axis,radial,65,130,2,0,.5)
    cylinder = Cylinder(world((20,0,0)),axis,radial,77.5,2,-angle,2*angle)
    caps = [world((x*k,y*k,z)) for k,z in ((1,0),(2,2)) for x,y in ((65,0),(63,16),(60,25))]
    sector = [world((20+x,y,z)) for z in (0,2) for x,y in ((62.,-46.5),(77.5,0),(62.,46.5))]
    with experimental_angular_patch(),experimental_trim_membership():
        model,(lower,upper) = _graph_children(cone,cylinder,caps,sector)
        cap,_,_ = model.project_to_face(lower.id,world((63,16,-1)))
        assert cap == pytest.approx(world((63,16,0)),abs=2e-13,rel=0)
        endpoint,_,_ = model.project_to_face(upper.id,world((80,-40,.5)))
        assert endpoint == pytest.approx(world((97.5,0,1)),abs=2e-13,rel=0)
        points = (world((78.75,20.,.5)),world((80,-40,.5)))
        projected,uv,distances = model.project_to_face_many(upper.id,points)
        reference = world((93.36497645246494,24.976593645436626,.9737867092787095))
        assert projected[0] == pytest.approx(reference,abs=2e-13,rel=0)
        assert projected[1] == pytest.approx(endpoint,abs=2e-13,rel=0)
        assert model.face_point(upper.id,*uv[0]) == pytest.approx(reference,abs=2e-13,rel=0)
        assert distances[0] > 0 and distances[1] > 0

        # Both parent rulings have the same dot with (-125,-25).
        # At height 31/32 only the final ruling belongs to the upper child.
        qz = (1+32.5**2)*31/32+32.5*190
        ruling,_,_ = model.project_to_face(upper.id,world((-125,-25,qz)))
        assert ruling == pytest.approx(world((95*60/64,95*25/64,31/32)),abs=2e-13,rel=0)
        # At height 5/4 both distinct finite ruling minima belong.
        qz = (1+32.5**2)*5/4+32.5*190
        with pytest.raises(GeometryError,match="nearest station or chart output is unresolved"):
            model.project_to_face(upper.id,world((-125,-25,qz)))



@pytest.mark.parametrize("reverse_edge",[False,True])
def test_saved_graph_query_uses_only_bound_owner_and_directed_endpoint_proof(reverse_edge,monkeypatch):
    from anygeometry import query_intersection
    from anygeometry.predicates import IntersectionQualificationPolicy
    from anygeometry.r4_trim_membership import experimental_trim_membership

    model,edge,cylinder,proof = _applied_cone_partition(2.,reverse_edge=reverse_edge)
    record = model.add_interior_edge(edge,(cylinder,),proof)
    other = model.add_face_from_loop(model.faces[cylinder].loop,surface=model.faces[cylinder].surface)
    with experimental_angular_patch(),experimental_trim_membership():
        document = to_dict(model)
        model = from_dict(document)
        edge_handle = model.handle("edge",edge)
        assert model.interior_edges[edge] == record
        for face_id in (*proof.cone_faces,cylinder):
            face_handle = model.handle("face",face_id)
            forward = query_intersection(model,edge_handle,face_handle)
            reverse = query_intersection(model,face_handle,edge_handle)
            assert forward.kind.value == reverse.kind.value == "contained",forward.diagnostics
            assert forward.certificate == reverse.certificate and forward.certificate.complete
            assert "retained_graph" in forward.certificate.algorithm
            first, = forward.components
            second, = reverse.components
            assert first.first_parameter_range.start == second.second_parameter_range.start == 0
            assert first.first_parameter_range.end == second.second_parameter_range.end == 1
            assert first.second_parameter_path == second.first_parameter_path
            assert first.witnesses == second.witnesses and first.witnesses[0] != first.witnesses[1]
            for witness,vertex in zip(first.witnesses,record.vertex_ids,strict=True):
                point = model.vertex_position(vertex)
                assert witness == pytest.approx(tuple(point),abs=forward.tolerance_used,rel=0)
            assert (first.witnesses[0][1] > first.witnesses[1][1]) == reverse_edge

        unbound = query_intersection(model,edge_handle,model.handle("face",other))
        assert unbound.kind.value == "unclassified" and not unbound.components
        owner_handle = model.handle("face",cylinder)
        limited = query_intersection(model,edge_handle,owner_handle,
                                     qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert limited.kind.value == "unclassified" and not limited.components
        assert any("root budget is exhausted" in detail for detail in limited.diagnostics)
        assert to_dict(model)["checksum"] == document["checksum"]

        bad = replace(proof,endpoint_keys=proof.endpoint_keys[::-1])
        with monkeypatch.context() as patch:
            patch.setitem(model._interior_edges,edge,replace(record,provenance=bad))
            refused = query_intersection(model,edge_handle,owner_handle)
            assert refused.kind.value == "unclassified" and not refused.components
            assert any("root identities changed" in detail for detail in refused.diagnostics)
        assert model.interior_edges[edge] == record
        assert to_dict(model)["checksum"] == document["checksum"]
