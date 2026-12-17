from dataclasses import replace

import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, from_dict, query_intersection, to_dict
from anygeometry import material_arrangement, surfaces
from anygeometry.batch_intersections import IntersectionBatchPolicy, _plan_content, apply_intersections, plan_intersections
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.exact_predicates import exact, exact_dot, exact_vector
from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.tolerance import TolerancePolicy


def _fixture(interior, extent, two_generators=False, *, tolerance=None):
    model = GeometryModel(tolerance=tolerance or TolerancePolicy(length=2.**-34,relative_length=2.**-55))
    faces,sheets = [],[]
    right_low,right_high = extent
    for index,(origin,low,high,radial) in enumerate(((0,0,1,1),(126 if two_generators else 6,right_low,right_high,-1))):
        if two_generators:
            arc = tuple((origin+radial*x,radial*y) for x,y in ((60,-25),(65,0),(60,25)))
            angles = (-.5,1.)
        elif index==0:
            arc = ((5,0),(3,4),(0,5)) if index in interior else ((3,4),(0,5),(-3,4))
            angles = (-.25,2.75)
        else:
            arc = ((1,0),(3,4),(6,5)) if index in interior else ((3,4),(6,5),(9,4))
            angles = (-2.5,2.75)
        a,b,c,d,e,f = model.add_points((x,y,height) for height in (low,high) for x,y in arc)
        edges = (model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(f,e,d),model.add_line(d,a))
        support = Cylinder((origin,0,low),(0,0,1),(radial,0,0),65 if two_generators else 5,high-low,*angles)
        face = model.add_face_from_loop(tuple(OrientedEdge(edge,True) for edge in edges),surface=support)
        sheet = model.add_sheet((face,))
        cap_use, = model.coedges_using_edge(edges[0])
        with model.transaction():
            model._put_structural("coedge",replace(model.coedges[cap_use],metadata={"authored_cap":index}))
        faces.append(model.handle("face",face))
        sheets.append(model.handle("sheet",sheet))
    return model,tuple(faces),tuple(sheets)


def _forbid_legacy_angles(monkeypatch):
    def forbid_snap(*_args):
        pytest.fail("parallel cylinder separation reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)


@pytest.mark.parametrize("center,radius,sense,gap_kind,far",[
    ((8,8),5,-1,"external",True),
    ((1,1),2.5,1,"nested",True),
    ((10+2.**-40,0),5,-1,"external",False),
    ((10+2.**-34,0),5,-1,"external",False),
    ((2.5-2.**-40,0),2.5,1,"nested",False),
])
def test_parallel_radial_separation_uses_pair_tolerance(center,radius,sense,gap_kind,far,monkeypatch):
    policy = TolerancePolicy(length=2.**-34,surface_residual=2.**-44,relative_length=2.**-55)
    model = GeometryModel(tolerance=policy)
    faces,sheets = [],[]
    for (x,y),r,orientation in (((0,0),5,1),(center,radius,sense)):
        scale = r/5
        a,b,c,d,e,f = model.add_points((x+orientation*scale*u,y+orientation*scale*v,z)
                                      for z in (0,1) for u,v in ((5,0),(3,4),(0,5)))
        edges = (model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(f,e,d),model.add_line(d,a))
        support = Cylinder((x,y,0),(0,0,1),(orientation,0,0),r,1,-.25,2.)
        face = model.add_face_from_loop(tuple(OrientedEdge(edge,True) for edge in edges),surface=support)
        faces.append(model.handle("face",face))
        sheets.append(model.handle("sheet",model.add_sheet((face,))))
    _forbid_legacy_angles(monkeypatch)
    before = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        for order in (faces,faces[::-1]):
            result = query_intersection(model,*order)
            if far:
                assert result.kind is IntersectionKind.DISJOINT
                assert result.diagnostics == (f"parallel_cylinder_{gap_kind}_radial_separation",)
                assert result.certificate.separation_bound >= policy.length
                bound = exact(result.certificate.separation_bound)
                distance_squared = exact_dot(exact_vector(center),exact_vector(center))
                if gap_kind=="external":
                    assert (5+exact(radius)+bound)**2 <= distance_squared
                else:
                    assert 0 <= 5-exact(radius)-bound
                    assert (5-exact(radius)-bound)**2 >= distance_squared
            else:
                assert result.kind is IntersectionKind.UNCLASSIFIED
                assert any(f"{gap_kind} cylinder gap reaches the pair tolerance" in item for item in result.diagnostics)
        if far:
            plan = plan_intersections(model,sheets,policy="connect")
            assert not plan.arrangements and not plan.coincident_contacts
        else:
            with pytest.raises(GeometryError,match=f"{gap_kind} cylinder gap reaches the pair tolerance"):
                plan_intersections(model,sheets,policy="connect")
    assert to_dict(model)==before


@pytest.mark.parametrize("gap",[2.**-31,2.**-34,2.**-40,-2.**-40])
def test_parallel_axial_separation_uses_pair_tolerance(gap,monkeypatch):
    policy = TolerancePolicy(length=2.**-34,surface_residual=2.**-44,relative_length=2.**-55)
    model,faces,sheets = _fixture((0,1),(1+gap,2+gap),tolerance=policy)
    _forbid_legacy_angles(monkeypatch)
    before = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        for order in (faces,faces[::-1]):
            result = query_intersection(model,*order)
            if gap > policy.length:
                assert result.kind is IntersectionKind.DISJOINT
                assert result.diagnostics == ("parallel_cylinder_axial_separation",)
                assert result.certificate.separation_bound == gap
            elif gap > 0:
                assert result.kind is IntersectionKind.UNCLASSIFIED
                assert any("axial cylinder gap reaches the pair tolerance" in item for item in result.diagnostics)
            else:
                assert result.kind is IntersectionKind.CROSS
                witnesses = {point for component in result.components for point in component.witnesses}
                assert witnesses == {(3.,4.,1+gap),(3.,4.,1.)}
        if gap > policy.length:
            plan = plan_intersections(model,sheets,policy="connect")
            assert not plan.arrangements and not plan.coincident_contacts
        else:
            diagnostic = ("axial cylinder gap reaches the pair tolerance" if gap > 0
                          else "atomic segment reaches the pair tolerance")
            with pytest.raises(GeometryError,match=diagnostic):
                plan_intersections(model,sheets,policy="connect")
    assert to_dict(model)==before


@pytest.mark.parametrize("interior,extent,two_generators,route",[
    ((),(.75,1.75),False,"exact"),
    ((1,),(.75,1.75),False,"topology_certified"),
    ((0,1),(.75,1.75),False,"exact"),
    ((0,1),(.75,1),False,"exact"),
    ((0,1),(0,1),False,"exact"),
    ((0,1),(.75,1.75),True,"exact"),
])
def test_parallel_crossing_retains_shared_joint_and_owner_only_seams(interior,extent,two_generators,route,monkeypatch):
    from anygeometry import r4_parallel_crossing
    from anygeometry.r4_tangent_embedded import ParallelCrossingContact

    model,faces,sheets = _fixture(interior,extent,two_generators)
    xy = {(63,16),(63,-16)} if two_generators else {(3,4)}
    expected = {((x,y,extent[0]),(x,y,1)) for x,y in xy}

    def forbid_snap(*_args):
        pytest.fail("parallel cylinder crossing reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        before = to_dict(model)
        cap_sources = [key for key,use in model.coedges.items() if "authored_cap" in use.metadata]
        forward = query_intersection(model,*faces)
        reverse = query_intersection(model,*faces[::-1])
        assert forward.kind is reverse.kind is IntersectionKind.CROSS
        assert {item.witnesses for item in forward.components} == expected
        assert tuple(item.witnesses for item in forward.components) == tuple(item.witnesses for item in reverse.components)
        for a,b in zip(forward.components,reverse.components,strict=True):
            assert a.first_parameter_path == b.second_parameter_path
            assert a.second_parameter_path == b.first_parameter_path
        bounded = query_intersection(model,*faces,qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert bounded.kind is IntersectionKind.UNCLASSIFIED and not bounded.components
        assert "predicate budget" in bounded.diagnostics[0]

        policy = IntersectionBatchPolicy(planning_mode=route)
        plan = plan_intersections(model,sheets[::-1],policy=policy)
        contact, = plan.coincident_contacts
        assert type(contact) is ParallelCrossingContact and not plan.arrangements
        assert len(contact.dividers) == len(interior)*len(xy)
        assert to_dict(model) == before
        if route=="exact":
            changed = replace(plan,coincident_contacts=(replace(contact,world_tolerance=2*contact.world_tolerance),))
            changed = replace(changed,content_checksum=_plan_content(changed))
            with pytest.raises(GeometryError,match="source contact changed"):
                apply_intersections(model,changed,policy=policy)
            assert to_dict(model) == before

        if interior==(0,1) and extent==(.75,1.75) and not two_generators:
            original = r4_parallel_crossing._fragment_divider
            observed = []

            def observe(candidate,*args):
                fragment = original(candidate,*args)
                assert candidate is not model and len(candidate.faces)==3
                observed.append(fragment)
                return fragment

            with monkeypatch.context() as observer:
                observer.setattr(r4_parallel_crossing,"_fragment_divider",observe)
                with pytest.raises(GeometryError,match="cancelled"):
                    apply_intersections(model,plan,policy=replace(policy,cancellation_check=lambda:bool(observed)))
            assert observed and to_dict(model) == before

        result = apply_intersections(model,plan,policy=policy)
        joints = {edge.id for edge in result.joint_edges}
        assert len(joints) == len(expected)
        descendants = [{ref.id for ref in model.resolve_ref(EntityRef("face",face.id))} for face in faces]
        assert [len(items) for items in descendants] == [1+len(xy)*(index in interior) for index in range(2)]
        assert not model.interior_edges
        endpoints = lambda edge: tuple(sorted(tuple(model.vertex_position(v)) for v in (edge.start,edge.end)))
        assert {endpoints(model.edges[edge]) for edge in joints} == expected
        for edge in joints:
            incident = set(model.faces_using_edge(edge))
            assert [len(incident & items) for items in descendants] == [1+(index in interior) for index in range(2)]
            assert "intersection_decomposition_seam" not in model.tags_for(EntityRef("edge",edge))
        expected_seams = set()
        for x,y in xy:
            if 0 in interior and extent[0]>0:
                expected_seams.add(((x,y,0),(x,y,extent[0])))
            if 1 in interior and extent[1]>1:
                expected_seams.add(((x,y,1),(x,y,extent[1])))
        seams = {edge for edge in model.edges if "intersection_decomposition_seam" in model.tags_for(EntityRef("edge",edge))}
        assert {endpoints(model.edges[edge]) for edge in seams} == expected_seams
        assert all(any(set(model.faces_using_edge(edge)) <= items for items in descendants) for edge in seams)
        for index,items in enumerate(descendants):
            for face in items:
                incident_uses = model._face_structural_uses[face]
                coedges = [model.coedges[coedge] for use in incident_uses for coedge in model.face_uses[use].coedge_ids]
                assert any(use.metadata.get("authored_cap")==index for use in coedges)
        for source in cap_sources:
            resolved = model.resolve_structural_key(("coedge",source))
            assert resolved and all("authored_cap" in model.coedges[key].metadata for _,key in resolved)
        assert model.validate_topology() == ()
        saved = to_dict(model)
        loaded = from_dict(saved)
        assert to_dict(loaded) == saved
        for edge in joints:
            for face in loaded.faces_using_edge(edge):
                relation = query_intersection(loaded,loaded.handle("edge",edge),loaded.handle("face",face))
                assert relation.kind is IntersectionKind.CONTAINED
                covers, = relation.components
                assert (covers.first_parameter_range.start,covers.first_parameter_range.end) == (0.,1.)
        replay = plan_intersections(loaded,sheets,policy=policy)
        reapplied = apply_intersections(loaded,replay,policy=policy)
        assert {handle.id for handle in reapplied.joint_edges} == joints
        assert reapplied.reused and to_dict(loaded) == saved
    assert to_dict(from_dict(saved)) == saved


def test_default_batch_refuses_parallel_axial_gap_without_mutation():
    # Pipes end to end across an axial gap of 2^-40, within the tolerance. With an R4 context on the exact verdict
    # refuses without mutation, as on main. Owner decision 2026-12-17 (touching pipes): with every opt-in off the
    # pre-R4 contact is published unproved (r4_unproved_answer) and the model joins as at a9698fc (2 faces, 10 edges,
    # 17 vertices, the counts of the exactly touching pair).
    gap = 2.**-40
    for context in (experimental_trim_membership, experimental_angular_patch):
        model, _, sheets = _fixture((0, 1), (1+gap, 2+gap))
        before = to_dict(model)
        with context():
            for order in (sheets, sheets[::-1]):
                with pytest.raises(GeometryError, match="axial cylinder gap reaches the pair tolerance"):
                    plan_intersections(model, order, policy="connect")
        assert to_dict(model) == before
    for order in (0, 1):
        model, _, sheets = _fixture((0, 1), (1+gap, 2+gap))
        plan = plan_intersections(model, sheets if order == 0 else sheets[::-1], policy="connect")
        apply_intersections(model, plan, policy="connect")
        assert (len(model.faces), len(model.edges), len(model.vertices)) == (2, 10, 17)
        assert model.validate_topology() == ()


@pytest.mark.parametrize(
    ("gap", "kind", "diagnostic"),
    [(0., IntersectionKind.TOUCH_POINT, None),
     (2.**-40, IntersectionKind.UNCLASSIFIED, "axial cylinder gap reaches the pair tolerance"),
     (2.**-22, IntersectionKind.DISJOINT, "parallel_cylinder_axial_separation"),
     (-.25, IntersectionKind.CROSS, "certified_curved_face_components")],
)
def test_default_query_parallel_axial_ends(gap, kind, diagnostic):
    policy = TolerancePolicy(length=2.**-34, surface_residual=2.**-44, relative_length=2.**-55)
    model, faces, _ = _fixture((0, 1), (1+gap, 2+gap), tolerance=policy)
    before = to_dict(model)
    for order in (faces, faces[::-1]):
        result = query_intersection(model, *order)
        assert result.kind is kind
        if diagnostic is not None:
            assert diagnostic in result.diagnostics
        if gap == 0:
            contact, = result.components
            assert contact.witnesses == ((3., 4., 1.),)
            assert contact.first_parameter is not None and contact.second_parameter is not None
        elif kind is IntersectionKind.DISJOINT:
            assert result.certificate.separation_bound == gap
    assert to_dict(model) == before


def test_default_parallel_query_refuses_an_axial_contact_outside_native_support():
    model, faces, _ = _fixture((0, 1), (1, 2))
    first = faces[0].id
    model.set_face_surface(first, replace(model.faces[first].surface, height=.5))
    before = to_dict(model)
    for order in (faces, faces[::-1]):
        result = query_intersection(model, *order)
        assert result.kind is IntersectionKind.UNCLASSIFIED
        assert any("authored axial bounds leave finite cylinder support" in item
                   for item in result.diagnostics)
        assert not result.components
    assert to_dict(model) == before
