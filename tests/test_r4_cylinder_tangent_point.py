"""Public R4 tangent-corner planning, exact merge and attachment binding."""

from dataclasses import replace
from math import atan2, pi, tau

import pytest

from anygeometry import Cylinder, EntityRef, GeometryError, GeometryModel, from_dict, query_intersection, to_dict
from anygeometry import material_arrangement, surfaces
from anygeometry.batch_intersections import _plan_content, apply_intersections, plan_intersections
from anygeometry.entities import OrientedEdge
from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_cylinder_tangent_point import CylinderTangentPointContact
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.tolerance import TolerancePolicy


def _fixture(*, internal=False, padded=False, gap=0., tolerance=None):
    model = GeometryModel(tolerance=tolerance or TolerancePolicy(length=2.**-34,relative_length=2.**-55))
    faces = []
    second = (32.5,1+gap,1,.5) if internal else (130,1+gap,-1,1.)
    for origin,level,direction,scale in ((0,0,1,1.),second):
        points = [(origin+direction*scale*x,direction*scale*y,z)
                  for z in (level,level+1) for x,y in ((65,0),(63,16),(60,25))]
        a,b,c,d,e,f = model.add_points(points)
        edges = (model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(d,e,f),model.add_line(d,a))
        cylinder = Cylinder((origin,0,level),(0,0,1),(direction,0,0),65*scale,1,
                            -.125 if padded else 0.,.625 if padded else atan2(25,60))
        face = model.add_face_from_loop(tuple(OrientedEdge(edge,forward) for edge,forward in
                                              zip(edges,(True,True,False,True),strict=True)),surface=cylinder)
        model.add_sheet((face,),name=f"Owner {origin}")
        faces.append(model.handle("face",face))
    return model,tuple(faces)


@pytest.mark.parametrize("internal",[False,True])
@pytest.mark.parametrize("gap,residual",[(2.**-31,1e-8),(2.**-40,2.**-44)])
def test_parallel_axial_separation_on_tangent_supports(internal,gap,residual,monkeypatch):
    policy = TolerancePolicy(length=2.**-34,surface_residual=residual,relative_length=2.**-55)
    model,faces = _fixture(internal=internal,gap=gap,tolerance=policy)
    before = to_dict(model)

    def forbid_snap(*_args):
        pytest.fail("tangent cylinder separation reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        for order in (faces,faces[::-1]):
            result = query_intersection(model,*order)
            if gap > policy.length:
                assert result.kind is IntersectionKind.DISJOINT
                assert result.diagnostics == ("parallel_cylinder_axial_separation",)
                assert result.certificate.separation_bound == gap
            else:
                assert result.kind is IntersectionKind.UNCLASSIFIED
                assert any("axial cylinder gap reaches the pair tolerance" in item for item in result.diagnostics)
        if gap > policy.length:
            plan = plan_intersections(model,faces,policy="connect")
            assert not (plan.arrangements or plan.coincident_contacts or plan.face_contacts)
        else:
            with pytest.raises(GeometryError,match="axial cylinder gap reaches the pair tolerance"):
                plan_intersections(model,faces,policy="connect")
    assert to_dict(model)==before


@pytest.mark.parametrize("internal,padded,reverse",[(False,False,False),(False,True,True),(True,True,False)])
def test_tangent_corner_preserves_its_exact_station_without_angle_snap(internal,padded,reverse,monkeypatch):
    model,faces = _fixture(internal=internal,padded=padded)
    operands = faces[::-1] if reverse else faces
    with experimental_angular_patch(),experimental_trim_membership():
        def legacy_angle(*_args):
            pytest.fail("the certified point reached the legacy angle snap")
        monkeypatch.setattr(surfaces,"_angle_on_sweep",legacy_angle)
        monkeypatch.setattr(material_arrangement,"_angle_on_sweep",legacy_angle)
        before = to_dict(model)
        plan = plan_intersections(model,operands,policy="connect")
        contact, = plan.face_contacts
        assert type(contact) is CylinderTangentPointContact
        assert contact.position == (65.,0.,1.)
        assert contact.face_ids == tuple(face.id for face in faces)
        assert contact.vertices[0] != contact.vertices[1] and not plan.arrangements
        assert to_dict(model)["checksum"] == before["checksum"]

        forward = query_intersection(model, *faces)
        reverse_query = query_intersection(model, *faces[::-1])
        assert forward.kind is reverse_query.kind is IntersectionKind.TOUCH_POINT
        witness, = forward.components
        swapped, = reverse_query.components
        assert witness.witnesses == swapped.witnesses == (contact.position,)
        assert witness.first_parameter == swapped.second_parameter
        assert witness.second_parameter == swapped.first_parameter
        assert forward.tolerance_used == reverse_query.tolerance_used == contact.world_tolerance
        bounded = query_intersection(model, *faces, qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert bounded.kind is IntersectionKind.UNCLASSIFIED and not bounded.components
        assert "predicate budget" in bounded.diagnostics[0]
        assert to_dict(model) == before

        corrupted = replace(plan,face_contacts=(replace(contact,vertices=contact.vertices[::-1]),))
        corrupted = replace(corrupted,content_checksum=_plan_content(corrupted))
        with pytest.raises(GeometryError,match="tangent point source changed"):
            apply_intersections(model,corrupted,policy="connect")
        assert to_dict(model)["checksum"] == before["checksum"]

        result = apply_intersections(model,plan,policy="connect")
        assert not result.joint_edges and model.validate_topology() == ()
        canonical, retired = sorted(contact.vertices)
        assert model.resolve_ref(EntityRef("vertex",retired)) == (EntityRef("vertex",canonical),)
        assert tuple(model.vertex_position(canonical)) == contact.position
        incident = {face for edge in model.edges_using_vertex(canonical) for face in model.faces_using_edge(edge)}
        assert incident == set(contact.face_ids)
        assert {item.target_id for item in model.attachments.values()} == incident
        for item in model.attachments.values():
            assert item.source_id == canonical and item.max_residual <= item.tolerance_used
            u,v = (value.start for value in item.target_parameters)
            assert u == pytest.approx(.2 if padded else 0.)
            assert v == float(item.target_id == faces[0].id)
            assert model.face_point(item.target_id,u,v) == pytest.approx(contact.position,abs=item.tolerance_used,rel=0)
        document = to_dict(model)
        loaded = from_dict(document)
        handles = tuple(loaded.handle("face",face.id) for face in faces)
        assert query_intersection(loaded, *handles) == forward
        for intent in ("connect","reuse_existing"):
            replay = plan_intersections(loaded,handles,policy=intent)
            repeated, = replay.face_contacts
            assert repeated.vertices == (canonical,canonical)
            assert apply_intersections(loaded,replay,policy=intent).reused
            assert to_dict(loaded)["checksum"] == document["checksum"]


@pytest.mark.parametrize("offset", [0., 2**-22, -2**-22])
def test_generated_cylinder_tangency_distinguishes_unbound_point_gap_and_span(offset):
    from anygeometry.generators import cylinder

    model = cylinder(1., 1., circumferential_segments=4)
    model.insert_model(cylinder(1., 1., origin=(2.,0.,1.+offset), circumferential_segments=4))
    for face in tuple(model.faces.values()):
        model.set_face_surface(face.id, replace(face.surface, start_angle=face.surface.start_angle - pi/4,
                                                sweep_angle=tau))
    faces = tuple(model.handle("face", index) for index in (1,6))
    before = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        forward = query_intersection(model, *faces)
        reverse = query_intersection(model, *faces[::-1])
        assert forward.kind is reverse.kind and forward.diagnostics == reverse.diagnostics
        if offset > 0:
            assert forward.kind is IntersectionKind.DISJOINT
            assert forward.diagnostics == ("parallel_cylinder_axial_separation",)
            assert forward.certificate.separation_bound == offset
            plan = plan_intersections(model, faces, policy="connect")
            assert not plan.face_contacts and not plan.coincident_contacts and not plan.arrangements
        else:
            assert forward.kind is IntersectionKind.UNCLASSIFIED and not forward.components
            diagnostic = "tangent_point_source" if offset == 0 else "junction_incidence"
            with pytest.raises(GeometryError, match=diagnostic):
                plan_intersections(model, faces, policy="connect")
            if offset == 0:
                assert diagnostic in forward.diagnostics[0]
            else:
                assert "tangent_point_source" not in forward.diagnostics[0]
        assert to_dict(model) == before


@pytest.mark.parametrize("interior_owners,opposed,route,with_holes", [
    ((), False, "exact", None),
    ((0,), False, "exact", None),
    ((1,), True, "topology_certified", None),
    ((0, 1), True, "exact", None),
    ((0, 1), False, "exact", "exact"),
    ((0, 1), False, "exact", "rounded"),
])
def test_two_cylinder_finite_tangent_span_survives_reload(interior_owners, opposed, route, with_holes, monkeypatch):
    from copy import deepcopy

    from anygeometry import r4_tangent_embedded
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from anygeometry.r4_ruling_contact_split import CoincidentRulingSplit
    from anygeometry.serialization import _checksum

    def loop_at(offset, direction, arc, heights):
        a,b,c,d,e,f = model.add_points((offset+direction*x,direction*y,z)
                                      for z in heights for x,y in arc)
        edges = (model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(f,e,d),model.add_line(d,a))
        return tuple(OrientedEdge(edge,True) for edge in edges)

    model = GeometryModel(tolerance=TolerancePolicy(length=2.**-34, relative_length=2.**-55))
    faces = []
    for index, (offset, level, direction) in enumerate(((0,0,1),(130,.75,-1))):
        arc = ((60,-25),(65,0),(60,25)) if index in interior_owners else ((65,0),(63,16),(60,25))
        loop = loop_at(offset,direction,arc,(level,level+1))
        reversed_axis = opposed and index==1
        support = Cylinder((offset,0,level+int(reversed_axis)),(0,0,-1 if reversed_axis else 1),
                           (direction,0,0),65,1,-.5,1.)
        face = model.add_face_from_loop(loop,surface=support)
        if with_holes:
            heights = ((.8125,.875),(.875,.9375))[index]
            via_y = 2**-26 if with_holes == "rounded" and index == 0 else 0
            hole = loop_at(offset,direction,((63,-16),(65,via_y),(63,16)),heights)
            hole = tuple(OrientedEdge(use.edge,False) for use in reversed(hole))
            with model.transaction():
                model._put_entity("face",replace(model.faces[face],holes=(hole,)))
        model.add_sheet((face,))
        faces.append(model.handle("face",face))

    def forbid_snap(*_args):
        pytest.fail("certified cylinder tangent span used the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    expected = (((65.,0.,.75),(65.,0.,.8125)),((65.,0.,.9375),(65.,0.,1.)),((65.,0.,.875),)) if with_holes else (
        ((65.,0.,.75),(65.,0.,1.)),)
    spans = tuple(item for item in expected if len(item)==2)
    with experimental_angular_patch(), experimental_trim_membership():
        policy = IntersectionBatchPolicy(planning_mode=route)
        before = to_dict(model)
        forward = query_intersection(model,*faces)
        reverse = query_intersection(model,*faces[::-1])
        if with_holes == "rounded":
            assert forward.kind is reverse.kind is IntersectionKind.UNCLASSIFIED
            assert forward.diagnostics == reverse.diagnostics and "tangent_span_source" in forward.diagnostics[0]
            with pytest.raises(GeometryError,match="exact outer and hole source boundaries"):
                plan_intersections(model,faces,policy=policy)
            assert to_dict(model) == before
            return
        assert forward.kind is reverse.kind is IntersectionKind.TANGENT
        assert tuple(item.witnesses for item in forward.components) == expected
        for original,swapped in zip(forward.components,reverse.components,strict=True):
            assert original.witnesses == swapped.witnesses
            assert original.first_parameter_path == swapped.second_parameter_path
            assert original.second_parameter_path == swapped.first_parameter_path
            assert original.first_parameter == swapped.second_parameter
            assert original.second_parameter == swapped.first_parameter
        plan = plan_intersections(model,faces[::-1],policy=policy)
        contact, = plan.coincident_contacts
        assert type(contact) is (r4_tangent_embedded.EmbeddedTangentContact if interior_owners else CoincidentRulingSplit)
        assert to_dict(model) == before

        if route == "exact":
            altered = replace(plan,coincident_contacts=(replace(contact,world_tolerance=2*contact.world_tolerance),))
            altered = replace(altered,content_checksum=_plan_content(altered))
            with pytest.raises(GeometryError,match="source contact changed"):
                apply_intersections(model,altered,policy=policy)
            assert to_dict(model) == before

        if interior_owners == (0,1) and not with_holes:
            install = r4_tangent_embedded.apply_embedded_tangent
            installed = []

            def observe(detached, *args):
                result = install(detached,*args)
                assert detached is not model and len(detached.interior_edges)==1
                installed.append(result)
                return result

            with monkeypatch.context() as observer:
                observer.setattr(r4_tangent_embedded,"apply_embedded_tangent",observe)
                cancelled = replace(policy,cancellation_check=lambda: bool(installed))
                with pytest.raises(GeometryError,match="cancelled"):
                    apply_intersections(model,plan,policy=cancelled)
            assert installed and to_dict(model) == before

        applied = apply_intersections(model,plan,policy=policy)
        edge_ids = tuple(handle.id for handle in applied.joint_edges)
        assert len(edge_ids) == len(spans)
        endpoints = {frozenset(tuple(model.vertex_position(vertex)) for vertex in (edge.start,edge.end))
                     for edge in (model.edges[edge_id] for edge_id in edge_ids)}
        assert endpoints == set(map(frozenset,spans))
        inside = tuple(faces[index].id for index in interior_owners)
        for edge_id in edge_ids:
            assert model.faces_using_interior_edge(edge_id) == inside
            assert set(model.faces_using_edge(edge_id)) == {face.id for face in faces} - set(inside)
        if with_holes:
            vertex_attachments = tuple(item for item in model.attachments.values()
                                       if item.source_kind == "vertex" and item.target_kind == "face")
            assert {item.target_id for item in vertex_attachments} == {face.id for face in faces}
            station, = {item.source_id for item in vertex_attachments}
            assert tuple(model.vertex_position(station)) == expected[-1][0]
        assert set(model.faces) == {face.id for face in faces} and not model.validate_topology()

        document = to_dict(model)
        if with_holes:
            truncated = deepcopy(document)
            truncated["interior_edges"].pop()
            truncated["checksum"] = _checksum(truncated)
            with pytest.raises(GeometryError,match="do not cover the certified source intervals"):
                from_dict(truncated)
        loaded = from_dict(document)
        assert to_dict(loaded) == document
        reread = query_intersection(loaded,*faces)
        assert reread.kind is IntersectionKind.TANGENT
        assert tuple(item.witnesses for item in reread.components) == expected
        for edge_id in edge_ids:
            for owner in faces:
                result = query_intersection(loaded,loaded.handle("edge",edge_id),owner)
                assert result.kind is IntersectionKind.CONTAINED
                covered, = result.components
                assert (covered.first_parameter_range.start,covered.first_parameter_range.end) == (0.,1.)
        replay = plan_intersections(loaded,faces,policy=policy)
        reused = apply_intersections(loaded,replay,policy=policy)
        assert reused.reused and {handle.id for handle in reused.joint_edges} == set(edge_ids)
        assert to_dict(loaded) == document
    assert to_dict(from_dict(document)) == document


def test_tangent_corner_requires_certified_remapping_for_a_second_cut():
    model,faces = _fixture()
    plate = model.add_plate(model.add_points(((-80,-80,.5),(80,-80,.5),(80,80,.5),(-80,80,.5))))
    with experimental_angular_patch(),experimental_trim_membership():
        before = to_dict(model)["checksum"]
        with pytest.raises(GeometryError,match="tangent points with competing edits"):
            plan_intersections(model,(*faces,model.handle("face",plate)),policy="connect")
        assert to_dict(model)["checksum"] == before

@pytest.mark.parametrize("left_shape,right_shape,protected",[
    ("via","via",False),("off_via","off_via",False),("off_via","corner",False),
    ("off_via","off_via",True),
])
def test_tangent_cap_retains_exact_directed_children_and_joint(left_shape,right_shape,protected,monkeypatch):
    from anygeometry.r4_trim_membership import certificate_for
    from anygeometry.rational_conic_span import RationalConicSpan

    model = GeometryModel(tolerance=TolerancePolicy(length=2.**-34,relative_length=2.**-55))
    faces = []
    for offset,level,direction,shape in ((0,0,1,left_shape),(130,1,-1,right_shape)):
        coordinates = {
            "via": ((60,-25),(65,0),(60,25)),
            "off_via": ((60,-25),(63,16),(60,25)),
            "corner": ((65,0),(63,16),(60,25)),
        }[shape]
        a,b,c,d,e,f = model.add_points((offset+direction*x,direction*y,z)
                                      for z in (level,level+1) for x,y in coordinates)
        edges = (model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(f,e,d),model.add_line(d,a))
        cylinder = Cylinder((offset,0,level),(0,0,1),(direction,0,0),65,1,-.5,1.)
        face = model.add_face_from_loop(tuple(OrientedEdge(edge,True) for edge in edges),surface=cylinder)
        model.add_sheet((face,),name=f"Owner {offset}")
        faces.append(model.handle("face",face))

    def legacy_angle(*_args):
        pytest.fail("the certified point reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",legacy_angle)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",legacy_angle)
    with experimental_angular_patch(),experimental_trim_membership():
        originals = [certificate_for(model, face.id) for face in faces]

        tagged_cap = model.faces[faces[0].id].loop[2].edge
        occurrence, = model.coedges_using_edge(tagged_cap)
        with model.transaction():
            model._put_structural("coedge",replace(model.coedges[occurrence],metadata={"origin":"tangent cap"}))
        if protected:
            model.add_member((tagged_cap,))
        before = to_dict(model)
        queried = query_intersection(model,*faces)
        assert queried.kind is IntersectionKind.TOUCH_POINT
        component, = queried.components
        assert component.witnesses == ((65.,0.,1.),)
        assert to_dict(model) == before
        if protected:
            with pytest.raises(GeometryError, match="bound source edge requires an explicit use or attachment remap"):
                plan_intersections(model,faces[::-1],policy="connect")
            assert to_dict(model) == before
            return
        plan = plan_intersections(model,faces[::-1],policy="connect")
        contact, = plan.face_contacts
        assert contact.position == (65.,0.,1.)
        assert to_dict(model)["checksum"] == before["checksum"]
        left, right = contact.ports
        assert left is not None
        assert (right is None) == (right_shape == "corner")

        bad_source = replace(left,edge=left.edge+1)
        corrupted = replace(plan,face_contacts=(replace(contact,ports=(bad_source,right)),))
        corrupted = replace(corrupted,content_checksum=_plan_content(corrupted))
        with pytest.raises(GeometryError,match="tangent point source changed"):
            apply_intersections(model,corrupted,policy="connect")
        assert to_dict(model)["checksum"] == before["checksum"]

        endpoints = {cap.edge:(model.edges[cap.edge].start,model.edges[cap.edge].end)
                     for cap in contact.ports if cap is not None}
        corners = {face.id:tuple(model.oriented_start_vertex(model.faces[face.id].loop[i])
                                 for i in model.faces[face.id].corners) for face in faces}
        result = apply_intersections(model,plan,policy="connect")
        assert not result.joint_edges and model.validate_topology() == ()
        assert len(model.attachments) == 2
        joint, = {attachment.source_id for attachment in model.attachments.values()}
        assert tuple(model.vertex_position(joint)) == contact.position
        if right_shape == "corner":
            assert joint == contact.vertices[1]
        for edge, (start, finish) in endpoints.items():
            first, second = (model.edges[child.id] for child in model.resolve_ref(EntityRef("edge",edge)))
            assert (first.start,first.end,second.start,second.end) == (start,joint,joint,finish)
            assert all(type(piece.curve) is RationalConicSpan for piece in (first,second))
            assert first.curve.exact_point(1) == second.curve.exact_point(0) == (65,0,1)
        for face, original in zip(faces, originals, strict=True):
            live = model.faces[face.id]
            assert tuple(model.oriented_start_vertex(live.loop[i]) for i in live.corners) == corners[face.id]
            trim = certificate_for(model,face.id)
            assert (trim.sides,trim.heights,trim.radius,trim.boundary_error) == (
                original.sides,original.heights,original.radius,original.boundary_error)
        payload = to_dict(model)
        loaded = from_dict(payload)
        children = loaded.structural_replacement_history()[("coedge",occurrence)]
        assert len(children) == 2
        assert all(loaded.coedges[key].metadata["origin"] == "tangent cap" for _,key in children)
        operands = tuple(loaded.handle("face",face.id) for face in faces)
        for policy in ("connect","reuse_existing"):
            replay = plan_intersections(loaded,operands,policy=policy)
            assert not replay.face_contacts[0].ports[0] and replay.face_contacts[0].vertices == (joint,joint)
            assert apply_intersections(loaded,replay,policy=policy).reused
            assert to_dict(loaded)["checksum"] == payload["checksum"]

@pytest.mark.parametrize("reverse_source",[False,True])
def test_reloaded_cap_accepts_another_tangent_without_changing_first_joint(reverse_source,monkeypatch):
    from anygeometry.rational_conic_span import RationalConicSpan

    model = GeometryModel(tolerance=TolerancePolicy(length=2.**-34,relative_length=2.**-55))

    def make_face(x0,y0,level,sign,via,reverse=False):
        coordinates = ((60,-25),via,(60,25))
        a,b,c,d,e,f = model.add_points((x0+sign*x,y0+sign*y,z)
                                      for z in (level,level+1) for x,y in coordinates)
        cap = model.add_arc(f,e,d) if reverse else model.add_arc(d,e,f)
        loop = (OrientedEdge(model.add_arc(a,b,c),True),
                OrientedEdge(model.add_line(c,f),True),OrientedEdge(cap,reverse),
                OrientedEdge(model.add_line(d,a),True))
        support = Cylinder((x0,y0,level),(0,0,1),(sign,0,0),65,1,-.5,1.)
        face = model.add_face_from_loop(loop,surface=support)
        model.add_sheet((face,))
        return model.handle("face",face),cap

    def legacy_angle(*_args):
        pytest.fail("the certified point reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",legacy_angle)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",legacy_angle)
    with experimental_angular_patch(),experimental_trim_membership():
        first,original_cap = make_face(0,0,0,1,(65,0),reverse_source)
        second,_ = make_face(130,0,1,-1,(65,0))
        plan = plan_intersections(model,(first,second),policy="connect")
        apply_intersections(model,plan,policy="connect")
        first_attachments = dict(model.attachments)
        first_joint, = {attachment.source_id for attachment in first_attachments.values()}
        assert tuple(model.vertex_position(first_joint)) == (65,0,1)

        third,_ = make_face(126,32,1,-1,(63,16))
        model = from_dict(to_dict(model))
        first,second,third = (model.handle("face",handle.id) for handle in (first,second,third))
        with model.transaction():
            for coedge in tuple(model.coedges.values()):
                edge = model.edges[coedge.edge_id]
                if type(edge.curve) is RationalConicSpan:
                    model._put_structural("coedge",replace(coedge,metadata={"origin":f"retained {edge.id}"}))
        before = to_dict(model)
        plan = plan_intersections(model,(third,first),policy="connect")
        contact, = plan.face_contacts
        assert contact.position == (63,16,1)
        port,other_port = contact.ports
        assert port is not None and other_port is not None
        old = model.edges[port.edge]
        assert type(old.curve) is RationalConicSpan
        occurrence, = model.coedges_using_edge(old.id)
        middle = old.curve._projected_parameter(contact.position)
        assert 0 < middle < 1
        assert port.curves == (old.curve.subcurve(0,middle),old.curve.subcurve(middle,1))
        assert to_dict(model)["checksum"] == before["checksum"]

        wrong_chart = replace(port,curves=port.curves[::-1])
        corrupt = replace(plan,face_contacts=(replace(contact,ports=(wrong_chart,other_port)),))
        corrupt = replace(corrupt,content_checksum=_plan_content(corrupt))
        with pytest.raises(GeometryError,match="tangent point source changed"):
            apply_intersections(model,corrupt,policy="connect")
        assert to_dict(model)["checksum"] == before["checksum"]

        applied = apply_intersections(model,plan,policy="connect")
        assert not applied.joint_edges and model.validate_topology() == ()
        children = tuple(model.edges[ref.id] for ref in model.resolve_ref(EntityRef("edge",old.id)))
        assert len(children) == 2 and tuple(edge.curve for edge in children) == port.curves
        left,right = children
        joint = left.end
        assert left.start == old.start and right.start == joint and right.end == old.end
        assert joint != first_joint and tuple(model.vertex_position(joint)) == contact.position
        assert all(model.attachments[key] == record for key,record in first_attachments.items())
        assert {item.target_id for item in model.attachments.values() if item.source_id==joint} == {first.id,third.id}
        descendants = model.resolve_ref(EntityRef("edge",original_cap))
        assert len(descendants) == 3 and set(descendants) >= {EntityRef("edge",edge.id) for edge in children}

        payload = to_dict(model)
        loaded = from_dict(payload)
        child_occurrences = loaded.structural_replacement_history()[("coedge",occurrence)]
        assert len(child_occurrences) == 2
        assert all(loaded.coedges[key].metadata["origin"] == f"retained {old.id}"
                   for _,key in child_occurrences)
        for pair in ((first,second),(first,third)):
            operands = tuple(loaded.handle("face",handle.id) for handle in pair)
            repeated = plan_intersections(loaded,operands,policy="connect")
            assert apply_intersections(loaded,repeated,policy="connect").reused
        assert to_dict(loaded)["checksum"] == payload["checksum"]


def test_serial_topology_route_carries_tangent_cap_ports():
    import pickle
    from anygeometry.batch_intersections import IntersectionBatchPolicy,TopologyCertifiedApplication

    model,faces = _fixture(padded=True)
    policy = IntersectionBatchPolicy(planning_mode="topology_certified")
    with experimental_angular_patch(),experimental_trim_membership():
        plan = plan_intersections(model,faces,policy=policy)
        point, = plan.face_contacts
        assert type(point) is CylinderTangentPointContact
        outcome = apply_intersections(model,pickle.loads(pickle.dumps(plan)),policy=policy)
        assert type(outcome) is TopologyCertifiedApplication
        assert len(model.attachments) == 2 and model.validate_topology() == ()
