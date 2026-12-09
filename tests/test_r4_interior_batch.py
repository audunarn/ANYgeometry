"""Public plan/apply controls for source-qualified finite contact incidence."""
from dataclasses import replace
from math import pi

import pytest

from anygeometry import GeometryError, apply_intersections, from_dict, plan_intersections, to_dict
from anygeometry.exact_curves import EllipticArc
from anygeometry.joint_edges import query_joint_edge
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import experimental_trim_membership
from test_r4_generated_event import model_pair


@pytest.mark.parametrize("native_count", [1, 2])
def test_partial_cap_shared_interior_exact_once(native_count):
    shift = 2**-34
    start = shift if native_count == 2 else 0.
    model, plate, side = model_pair(start=start, sweep=pi/2-start-shift)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, (plate,side), policy="connect")
        item, = plan.interior_contacts
        assert not plan.arrangements
        snapshot = to_dict(model)
        with pytest.raises(GeometryError, match="content binding"):
            apply_intersections(model,replace(plan,interior_contacts=()),policy="connect")
        assert to_dict(model) == snapshot
        outcome = apply_intersections(model,plan,policy="connect")
        edge_id, = [h.id for h in outcome.joint_edges]
        assert set(model.faces) == {plate,side}
        assert model.interior_edges_for_face(plate) == model.interior_edges_for_face(side) == (edge_id,)
        edge = model.edges[edge_id]
        assert type(edge.curve) is EllipticArc
        for i, (station, endpoint) in enumerate(zip(item.stations,item.event.endpoints,strict=True)):
            vertex = (edge.start,edge.end)[i]
            incident = set(model.edges_using_vertex(vertex))-{edge_id}
            if endpoint.kind == "native":
                assert not incident
            else:
                assert len(incident) == 2
                assert tuple(model.vertex_position(vertex)) == tuple(map(float,station.world))
        assert sum(s is None for s in item.stations) == native_count
        assert query_joint_edge(model,edge_id).declared
        assert len(query_joint_edge(model,edge_id).sheets) == 2
        prepared = to_dict(model)
        assert apply_intersections(model,plan,policy="connect").reused
        assert to_dict(model) == prepared
        restored = from_dict(prepared)
        assert to_dict(restored) == prepared
        assert restored.interior_edges_for_face(side) == (edge_id,)
        durable = restored.interior_edges[edge_id]
        for stored, original in zip(durable.endpoint_stations,item.stations,strict=True):
            if original is None:
                assert stored.ruling is None and stored.native_parameter in (0,1)
            else:
                assert stored.ruling.edge_id == original.edge_id and stored.ruling.parameter == original.parameter
        replay = plan_intersections(restored,(plate,side),policy="connect")
        assert replay.existing_cap_edges == (edge_id,)
        again = apply_intersections(restored,replay,policy="connect")
        assert again.reused and [h.id for h in again.joint_edges] == [edge_id]
        assert to_dict(restored) == prepared


def test_fully_authored_pair_keeps_existing_arrangement():
    model, plate, side = model_pair()
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, (plate,side), policy="connect")
    assert not plan.interior_contacts
    assert any(a.face_id == side and len(a.cells) == 2 for a in plan.arrangements)

def test_partial_and_complete_caps_keep_real_cylinder_partition_on_one_plate():
    from anygeometry.entities import OrientedEdge
    from anygeometry.surfaces import Cylinder
    from anygeometry.entities import EntityRef
    model, plate, partial = model_pair(sweep=pi/2-2**-34, bounds=(-25,25))
    a,b,c,d,e,f = model.add_points([(12+x,y,z) for z in (0,2) for x,y in ((5,0),(4,3),(0,5))])
    uses = tuple(OrientedEdge(edge,forward) for edge,forward in (
        (model.add_arc(a,b,c), True), (model.add_line(c,f), True),
        (model.add_arc(d,e,f), False), (model.add_line(a,d), False)))
    complete = model.add_face_from_loop(uses, surface=Cylinder((12,0,0),(0,0,1),(1,0,0),5,2,0,1.7))
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model,(plate,partial,complete),policy="connect")
        assert len(plan.interior_contacts) == 2
        assert [a.face_id for a in plan.arrangements] == [complete]
        result = apply_intersections(model,plan,policy="connect")
    assert len(result.joint_edges) == 2
    children = {ref.id for ref in model.resolve_ref(EntityRef("face",complete))}
    assert len(children) == 2
    assert complete not in model.faces
    partial_edge, = model.interior_edges_for_face(partial)
    complete_edge, = set(model.interior_edges_for_face(plate))-{partial_edge}
    assert set(model.faces_using_edge(complete_edge)) == children
    assert model.faces_using_interior_edge(complete_edge) == (plate,)
    assert query_joint_edge(model,complete_edge).declared
    assert len(query_joint_edge(model,complete_edge).sheets) == 2

    restored = from_dict(to_dict(model))
    with experimental_angular_patch(), experimental_trim_membership():
        for child in sorted(children):
            plan = plan_intersections(restored,(plate,child),policy="connect")
            assert plan.existing_cap_edges == (complete_edge,)
            assert apply_intersections(restored,plan,policy="connect").reused


def test_same_circle_angular_overlaps_refuse_before_graph_identity():
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry.r4_interior_batch import _check_open_components
    model, plate, side = model_pair(start=2**-34, sweep=1.5)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model,(plate,side),policy="connect")
        item, = plan.interior_contacts
        with pytest.raises(GeometryError,match="overlapping authored angular sectors"):
            _check_open_components((item,item),{side:MaterialDomain.from_model(model,side)},lambda: None)

def test_ruling_split_uses_source_station_without_a_resampled_vertex(monkeypatch):
    from fractions import Fraction
    from anygeometry.edge_attachment_remapping import split_edge_attachments
    from anygeometry.r4_interior_batch import RulingStation

    model, plate, side = model_pair(start=0., sweep=pi/2-2**-34, height=.6)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, (plate,side), policy="connect")
        station, = [s for s in plan.interior_contacts[0].stations if s is not None]
        assert type(station) is RulingStation and all(Fraction(float(x)) == x for x in station.world)
        snapshot = to_dict(model)
        with pytest.raises(GeometryError, match="source ruling"):
            with model.transaction():
                split_edge_attachments(model, station.edge_id, float(station.parameter),
                                       ruling_station=replace(station, parameter=station.parameter/2))
        assert to_dict(model) == snapshot
        actual_sample = model.sample_edge
        def sample(edge,t):
            if edge == station.edge_id and len(t) == 1 and t[0] == float(station.parameter):
                pytest.fail("source-bound ruling split resampled its vertex")
            return actual_sample(edge,t)
        monkeypatch.setattr(model, "sample_edge", sample)
        result = apply_intersections(model, plan, policy="connect")
        joint, = result.joint_edges
        edge = model.edges[joint.id]
        assert station.world in [tuple(Fraction(x) for x in model.vertex_position(v)) for v in (edge.start,edge.end)]
