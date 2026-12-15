from dataclasses import replace

import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, apply_intersections, from_dict, plan_intersections, query_intersection, to_dict
from anygeometry import r4_parallel_crossing, surfaces
from anygeometry.batch_intersections import IntersectionBatchPolicy, _plan_content
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.predicates import IntersectionKind
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import OrthogonalCylinderTrim, certificate_for, experimental_trim_membership
from anygeometry.tolerance import TolerancePolicy


HOLE = (.8125,.9375)


def fixture(hole_levels, *, off_cut=False, two_generators=False, tolerance=None, right_height=.75):
    model = GeometryModel(tolerance=tolerance or TolerancePolicy(length=2.**-34,relative_length=2.**-55))
    faces,sheets,cap_labels = [],[],[]
    distance = 126 if two_generators else 120
    outer = ((56,-33),(65,0),(56,33)) if two_generators else ((65,0),(60,25),(33,56))

    def loop(arc,low,high,origin,sense):
        a,b,c,d,e,f = model.add_points((origin+sense*x,y,z) for z in (low,high) for x,y in arc)
        edges = (model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(f,e,d),model.add_line(d,a))
        return tuple(OrientedEdge(edge,True) for edge in edges)

    for index,(origin,sense) in enumerate(((0,1),(distance,-1))):
        z = right_height if origin else 0.
        start = -.7 if two_generators else (-1.8 if origin else -.1)
        support = Cylinder((origin,0,z),(0,0,1),(sense,0,0),65,1,start,1.9)
        face = model.add_face_from_loop(loop(outer,z,z+1,origin,sense),surface=support)
        crossing = ((60,-25),(63,-16),(65,0)) if two_generators else ((63,16),(60,25),(56,33))
        holes = [loop(crossing,low,high,origin,sense) for low,high in hole_levels[index]]
        if off_cut and index==0:
            holes.append(loop(((56,33),(52,39),(39,52)),.25,.5,origin,sense))
        holes = tuple(tuple(OrientedEdge(use.edge,False) for use in reversed(hole)) for hole in holes)
        with model.transaction():
            model._put_entity("face",replace(model.faces[face],holes=holes))
        sheet = model.add_sheet((face,))
        for number,hole in enumerate(holes[:len(hole_levels[index])]):
            cap = hole[1].edge
            original, = model.coedges_using_edge(cap)
            name = f"{index}-{number}"
            with model.transaction():
                model._put_structural("coedge",replace(model.coedges[original],metadata={"hole_cap":name}))
            cap_labels.append((original,name,cap))
        faces.append(model.handle("face",face))
        sheets.append(model.handle("sheet",sheet))
    return model,tuple(faces),tuple(sheets),tuple(cap_labels)


@pytest.mark.parametrize("left,right,off_cut,two_generators,route",[
    ((HOLE,),(),False,False,"exact"),
    ((HOLE,),(HOLE,),False,False,"topology_certified"),
    (((.78125,.8125),(.875,.9375)),(),True,False,"exact"),
    ((HOLE,),(),False,True,"exact"),
])
def test_parallel_cut_opens_holes_without_edges_in_void(left,right,off_cut,two_generators,route,monkeypatch):
    model,faces,sheets,cap_labels = fixture((left,right),off_cut=off_cut,two_generators=two_generators)
    xy = (63,-16) if two_generators else (60,25)
    breaks = sorted({.75,1.,*(z for intervals in (left,right) for span in intervals for z in span)})

    def in_hole(z,holes):
        return any(a<z<b for a,b in holes)

    spans = {((*xy,a),(*xy,b)) for a,b in zip(breaks,breaks[1:])
             if not in_hole((a+b)/2,(*left,*right))}
    if two_generators:
        spans.add(((63,16,.75),(63,16,1.)))

    def forbid_snap(*_args):
        pytest.fail("through-hole source used the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        before = to_dict(model)
        policy = IntersectionBatchPolicy(planning_mode=route)
        for operands in (faces,faces[::-1]):
            query = query_intersection(model,*operands)
            assert query.kind is IntersectionKind.CROSS and {item.witnesses for item in query.components} == spans
        plan = plan_intersections(model,sheets[::-1],policy=policy)
        contact, = plan.coincident_contacts
        assert not plan.arrangements and to_dict(model)==before
        if route=="exact" and not two_generators:
            altered = replace(plan,coincident_contacts=(replace(contact,dividers=contact.dividers[1:]),))
            altered = replace(altered,content_checksum=_plan_content(altered))
            with pytest.raises(GeometryError,match="source contact changed"):
                apply_intersections(model,altered,policy=policy)
            assert to_dict(model)==before

        if left==(HOLE,) and not right and not two_generators:
            original = r4_parallel_crossing._fragment_divider
            installed = []

            def observe(candidate,*args):
                result = original(candidate,*args)
                assert candidate is not model and len(candidate.faces)==3
                installed.append(result)
                return result

            with monkeypatch.context() as observer:
                observer.setattr(r4_parallel_crossing,"_fragment_divider",observe)
                with pytest.raises(GeometryError,match="cancelled"):
                    apply_intersections(model,plan,policy=replace(policy,cancellation_check=lambda:bool(installed)))
            assert installed and to_dict(model)==before

        made = apply_intersections(model,plan,policy=policy)
        joints = {edge.id for edge in made.joint_edges}
        owners = tuple({ref.id for ref in model.resolve_ref(EntityRef("face",face.id))} for face in faces)
        assert [len(items) for items in owners] == ([3,3] if two_generators else [2,2])
        assert not model.interior_edges and model.validate_topology() == ()
        for index,group in enumerate(owners):
            assert sum(len(model.faces[face].holes) for face in group) == int(off_cut and index==0)
            if (left,right)[index]:
                assert sum(type(certificate_for(model,face,material_holes=True)) is OrthogonalCylinderTrim
                           for face in group) == 2

        def endpoints(edge):
            record = model.edges[edge]
            return tuple(sorted(tuple(model.vertex_position(vertex)) for vertex in (record.start,record.end)))

        assert {endpoints(edge) for edge in joints} == spans
        for edge in joints:
            assert all(len(set(model.faces_using_edge(edge)) & items)==2 for items in owners)
            assert "intersection_decomposition_seam" not in model.tags_for(EntityRef("edge",edge))
        for edge in model.edges:
            a,b = endpoints(edge)
            if a[:2]!=xy or b[:2]!=xy:
                continue
            midpoint = (a[2]+b[2])/2
            incidence = set(model.faces_using_edge(edge))
            for group,holes in zip(owners,(left,right),strict=True):
                if in_hole(midpoint,holes):
                    assert not incidence & group
            assert incidence
            if edge not in joints:
                assert "intersection_decomposition_seam" in model.tags_for(EntityRef("edge",edge))
                assert sum(bool(incidence & group) for group in owners)==1
        for original,label,_ in cap_labels:
            children = model.resolve_structural_key(("coedge",original))
            assert len(children)==2 and all(model.coedges[key].metadata["hole_cap"]==label for _,key in children)

        saved = to_dict(model)
        loaded = from_dict(saved)
        assert to_dict(loaded)==saved
        repeated = apply_intersections(loaded,plan_intersections(loaded,sheets,policy=policy),policy=policy)
        assert repeated.reused and {item.id for item in repeated.joint_edges}==joints and to_dict(loaded)==saved
        for edge in joints:
            for owner in loaded.faces_using_edge(edge):
                result = query_intersection(loaded,loaded.handle("edge",edge),loaded.handle("face",owner))
                assert result.kind is IntersectionKind.CONTAINED
                interval = result.components[0].first_parameter_range
                assert (interval.start,interval.end)==(0.,1.)
    assert to_dict(from_dict(saved))==saved


def test_hole_cap_with_member_requires_remap():
    model,faces,_,labels = fixture(((HOLE,),()))
    model.add_member((labels[0][2],))
    before = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        assert query_intersection(model,*faces).kind is IntersectionKind.CROSS
        with pytest.raises(GeometryError,match="source edge requires an explicit use or attachment remap"):
            plan_intersections(model,faces,policy="connect")
    assert to_dict(model)==before


@pytest.mark.parametrize("route,relative",[("exact",False),("topology_certified",True)])
def test_aligned_hole_caps_keep_isolated_transverse_point(route,relative,monkeypatch):
    tolerance = TolerancePolicy(length=2**-38,relative_length=2**-28 if relative else 2**-55)
    model,faces,sheets,_ = fixture((((.8125,.875),),((.875,.9375),)),tolerance=tolerance)
    point = (60.,25.,.875)
    spans = {((60.,25.,.75),(60.,25.,.8125)),((60.,25.,.9375),(60.,25.,1.))}
    policy = IntersectionBatchPolicy(planning_mode=route)

    def forbid_snap(*_args):
        pytest.fail("isolated transverse point used the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        before = to_dict(model)
        queried = query_intersection(model,*faces)
        assert queried.kind is IntersectionKind.CROSS
        assert {item.witnesses for item in queried.components} == spans | {(point,)}
        plan = plan_intersections(model,sheets[::-1],policy=policy)
        contact, = plan.coincident_contacts
        assert len(contact.isolated)==1 and contact.isolated[0][0].position==point
        assert contact.isolated[0][1]==() and len(contact.dividers)==2
        assert to_dict(model)==before

        if not relative:
            changed = replace(plan,coincident_contacts=(replace(contact,isolated=()),))
            changed = replace(changed,content_checksum=_plan_content(changed))
            with pytest.raises(GeometryError,match="source contact changed"):
                apply_intersections(model,changed,policy=policy)
            assert to_dict(model)==before

            bind = r4_parallel_crossing.bind_parallel_points
            observed = []

            def observe(candidate,*args):
                assert candidate is not model and len(candidate.faces)==4
                observed.append(candidate.revision)
                return bind(candidate,*args)

            with monkeypatch.context() as observer:
                observer.setattr(r4_parallel_crossing,"bind_parallel_points",observe)
                with pytest.raises(GeometryError,match="cancelled"):
                    apply_intersections(model,plan,policy=replace(policy,cancellation_check=lambda:bool(observed)))
            assert observed and to_dict(model)==before

        result = apply_intersections(model,plan,policy=policy)
        joints = {edge.id for edge in result.joint_edges}
        descendants = tuple({ref.id for ref in model.resolve_ref(EntityRef("face",face.id))} for face in faces)
        assert [len(items) for items in descendants]==[2,2]
        vertices = [item for item in model.attachments.values() if item.source_kind=="vertex"]
        assert len(vertices)==4 and {item.target_id for item in vertices}==set.union(*descendants)
        vertex, = {item.source_id for item in vertices}
        assert tuple(model.vertex_position(vertex))==point
        assert all(item.evidence.value=="exact" and item.max_residual<=item.tolerance_used for item in vertices)

        def edge_points(edge_id):
            edge = model.edges[edge_id]
            return tuple(sorted(tuple(model.vertex_position(key)) for key in (edge.start,edge.end)))

        assert {edge_points(edge_id) for edge_id in joints}==spans
        seam_owners = set()
        for edge_id in model.edges_using_vertex(vertex):
            a,b = edge_points(edge_id)
            if a[:2]!=point[:2] or b[:2]!=point[:2]:
                continue
            owning_side = 0 if a==point else 1
            assert set(model.faces_using_edge(edge_id))==descendants[owning_side]
            assert "intersection_decomposition_seam" in model.tags_for(EntityRef("edge",edge_id))
            seam_owners.add(owning_side)
        assert seam_owners=={0,1}

        saved = to_dict(model)
        loaded = from_dict(saved)
        replay = plan_intersections(loaded,sheets,policy=policy)
        if relative:
            assert any(item.world_tolerance!=contact.world_tolerance for item in replay.coincident_contacts)
        reused = apply_intersections(loaded,replay,policy=policy)
        assert reused.reused and {edge.id for edge in reused.joint_edges}==joints
        assert to_dict(loaded)==saved and not loaded.validate_topology()
    assert to_dict(from_dict(saved))==saved


def test_transverse_axial_singleton_retains_exact_point_on_both_caps():
    model,faces,sheets,_ = fixture(((),()),right_height=1.)
    with experimental_angular_patch(),experimental_trim_membership():
        queried = query_intersection(model,*faces)
        assert queried.kind is IntersectionKind.TOUCH_POINT
        assert queried.components[0].witnesses == ((60.,25.,1.),)
        plan = plan_intersections(model,sheets,policy="connect")
        contact, = plan.coincident_contacts
        assert len(contact.isolated)==1 and not contact.spans and not contact.dividers
        assert not apply_intersections(model,plan,policy="connect").joint_edges
        assert {face.id for face in faces}==set(model.faces)
        attachments = tuple(model.attachments.values())
        assert len(attachments)==2 and {item.target_id for item in attachments}==set(model.faces)
        vertex, = {item.source_id for item in attachments}
        assert tuple(model.vertex_position(vertex))==(60.,25.,1.)
        saved = to_dict(model)
        loaded = from_dict(saved)
        replay = plan_intersections(loaded,sheets[::-1],policy="connect")
        assert apply_intersections(loaded,replay,policy="connect").reused
        assert to_dict(loaded)==saved
