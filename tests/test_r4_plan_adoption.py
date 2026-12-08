"""Private whole-plan transport uses real source-qualified cap and point plans."""
from contextlib import contextmanager
from dataclasses import replace
import json
from math import pi
from pathlib import Path
import subprocess
import sys

import pytest

from anygeometry import (Cylinder, GeometryError, GeometryModel, apply_intersections,
                         plan_intersections, read_geometry, to_dict, write_geometry)
from anygeometry.batch_intersections import IntersectionBatchPolicy, _plan_content
from anygeometry.algebraic_trim_span import AlgebraicTrimSpan
from anygeometry.definition_binding import definition_checksum
from anygeometry.entities import OrientedEdge
from anygeometry.plan_adoption import (PlanAdoptionRefused, _adopt_r4_intersection_plan,
                                       _encode_r4_intersection_plan, adopt_intersection_plan,
                                       encode_intersection_plan)
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_algebraic_ports import AlgebraicCut
from anygeometry.r4_generated_event import CapTraceEvent
from anygeometry.r4_interior_batch import InteriorContact, RulingStation
from anygeometry.r4_partial_plate_cap import PartialPlateCapTrace
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.rational_conic_span import RationalConicSpan
from anygeometry.structural import AttachmentTargetKind
from anygeometry.tolerance import TolerancePolicy

from test_plan_adoption import _plates
from test_r4_coincident_cylinders import NEXT, QUARTER, Sectors
from test_r4_cone_interior import _public_pair
from test_r4_generated_event import model_pair
from test_r4_nonparallel_cylinders import _skew, _skew_ports
from test_r4_trim_membership import _sector


@contextmanager
def active_r4():
    with experimental_angular_patch(), experimental_trim_membership():
        yield


def _policy(mode):
    return IntersectionBatchPolicy(planning_mode=mode, seam_policy="baseline")


def _make_source(case):
    if case.startswith("member"):
        model,_face = _sector()
        model.set_document_settings(tolerance=TolerancePolicy(length=2.**-40, relative_length=2.**-33))
        a,b,c = model.add_points(((-9.,4.,1.),(3.,4.,1.),(7.,4.,1.)))
        edges = (model.add_line(a,b),model.add_line(b,c))
        reverse = case == "member_reversed"
        uses = tuple(OrientedEdge(edge,not reverse) for edge in (edges[::-1] if reverse else edges))
        model.add_member(uses)
        return model
    if case != "point":
        return model_pair(holed=case == "hole")[0]
    fixture = Sectors()
    model = fixture.model
    for face in (fixture.face(QUARTER), fixture.face(NEXT, (2, 4))):
        model.add_sheet((face,))
        model.set_face_parameterization(face, model.faces[face].surface)
    return model


def _operands(model):
    return (*tuple(model.handle("face",identifier) for identifier in model.faces),
            *tuple(model.handle("member",identifier) for identifier in model.members))


def _sheet_operands(model):
    return tuple(model.handle("sheet", identifier) for identifier in sorted(model.sheets))


def _worker_packet(source, target, mode, job, *, sheets=False):
    import os

    args = [sys.executable, "-B", str(Path(__file__).resolve()), str(source), str(target), mode, job]
    if sheets:
        args.append("sheets")
    result = subprocess.run(
        args, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) != os.getpid()
    return target.read_bytes()


@pytest.mark.parametrize("case,mode,joint_count", [
    ("plain", "exact", 1),
    ("hole", "exact", 2),
    ("point", "topology_certified", 0),
    ("point", "exact", 0),
    ("member", "exact", 0),
    ("member_reversed", "exact", 0),
])
def test_active_r4_source_plan_adopts_from_a_fresh_process(case, mode, joint_count, tmp_path):
    source = tmp_path / "source.json"
    packet_path = tmp_path / "plan.json"
    out = tmp_path / "applied.json"
    job = "r4-source-plan-test"
    policy = _policy(mode)
    with active_r4():
        write_geometry(source, _make_source(case))
        packet = _worker_packet(source, packet_path, mode, job)
        owner = read_geometry(source)
        original = to_dict(owner)
        kwargs = dict(policy=policy, operands=_operands(owner), job_id=job,
                      expected_source_checksum=original["checksum"]["value"])
        assert json.loads(packet)["version"] == 3
        with pytest.raises(PlanAdoptionRefused, match="active R4 plans require the owner process") as error:
            adopt_intersection_plan(owner, packet, **kwargs)
        assert error.value.reason == "registry_route"
        with pytest.raises(PlanAdoptionRefused, match="another job"):
            _adopt_r4_intersection_plan(owner, packet, **{**kwargs, "job_id": "other-job"})
        plan = _adopt_r4_intersection_plan(owner, packet, **kwargs)
        assert to_dict(owner) == original
        assert _encode_r4_intersection_plan(plan, job_id=job) == packet
        with pytest.raises(PlanAdoptionRefused):
            encode_intersection_plan(plan, job_id=job)
        pairs = {}
        for arrangement in plan.arrangements:
            for path in arrangement.paths:
                event = path.event
                if event is None:
                    continue
                assert type(event) is CapTraceEvent
                if arrangement.face_id == event.face_id:
                    assert path.curve is event.curve
                else:
                    assert path.curve is not event.curve
                pairs.setdefault(id(event), set()).add(arrangement.face_id)
        assert len(pairs) == joint_count and all(len(face_ids) == 2 for face_ids in pairs.values())

        member_uses = {member.id:member.edge_use_ids for member in owner.members.values()}
        applied = apply_intersections(owner, plan, policy=policy)
        assert len(applied.joint_edges) == joint_count
        if case == "point":
            assert sorted(owner.attachments) == [1, 2]
            point, = plan.coincident_contacts
            assert {item.source_id for item in owner.attachments.values()} == {point.source_id}
        if case.startswith("member"):
            member, = owner.members.values()
            attachment, = owner.attachments.values()
            junction, = owner.junctions.values()
            station = .25 if case == "member_reversed" else .75
            assert member.edge_use_ids == member_uses[member.id]
            assert attachment.target_kind is AttachmentTargetKind.FACE
            assert attachment.member_id == member.id and attachment.id in junction.attachment_ids
            assert attachment.member_range.start == attachment.member_range.end == station
        assert owner.validate_topology() == ()
        write_geometry(out, owner)
        assert to_dict(read_geometry(out)) == to_dict(owner)

        control = read_geometry(source)
        serial = plan_intersections(control, _operands(control), policy=policy)
        assert serial.content_checksum == plan.content_checksum
        apply_intersections(control, serial, policy=policy)
        assert to_dict(control) == to_dict(owner)

    model = read_geometry(source)
    with pytest.raises(PlanAdoptionRefused, match="requires both active angular contexts"):
        _adopt_r4_intersection_plan(model, packet, **kwargs)


@pytest.mark.parametrize("native_count,mode", [(1, "exact"), (2, "topology_certified")])
def test_private_interior_cap_transport_can_replay_its_saved_joint(native_count, mode, tmp_path):
    source = tmp_path / "source.json"
    saved = tmp_path / "interior.json"
    policy = _policy(mode)
    shift = 2**-34
    start = shift if native_count == 2 else 0.
    with active_r4():
        model,plate,side = model_pair(start=start, sweep=pi/2-start-shift)
        write_geometry(source, model)
        packet = _worker_packet(source, tmp_path/"cap-plan.json", mode, "interior-create")
        owner = read_geometry(source)
        before = to_dict(owner)
        plan = _adopt_r4_intersection_plan(owner, packet, policy=policy, operands=_operands(owner),
                       job_id="interior-create", expected_source_checksum=before["checksum"]["value"])
        assert to_dict(owner) == before and not plan.arrangements
        contact, = plan.interior_contacts
        assert type(contact) is InteriorContact and type(contact.event) is CapTraceEvent
        assert sum(station is None for station in contact.stations) == native_count
        apply = apply_intersections(owner, plan, policy=policy)
        edge, = (handle.id for handle in apply.joint_edges)
        joint = owner.interior_edges[edge]
        assert joint.face_ids == tuple(sorted((plate,side))) and len(set(joint.vertex_ids)) == 2
        for endpoint, station in zip(joint.endpoint_stations, contact.stations, strict=True):
            if station is None:
                assert endpoint.ruling is None and endpoint.native_parameter in (0,1)
            else:
                assert type(station) is RulingStation
                assert endpoint.ruling.edge_id == station.edge_id and endpoint.ruling.parameter == station.parameter
        write_geometry(saved, owner)
        control = read_geometry(source)
        apply_intersections(control, plan_intersections(control, _operands(control), policy=policy), policy=policy)
        assert to_dict(control) == to_dict(owner)

        reloaded = read_geometry(saved)
        saved_document = to_dict(reloaded)
        assert saved_document == to_dict(owner)
        kwargs = dict(policy=policy, operands=_operands(reloaded),
                      expected_source_checksum=saved_document["checksum"]["value"])
        with pytest.raises(PlanAdoptionRefused, match="requires pure live-edge replay") as failure:
            _adopt_r4_intersection_plan(reloaded, packet, job_id="interior-create", **kwargs)
        assert failure.value.reason == "registry_route" and to_dict(reloaded) == saved_document
        replay_packet = _worker_packet(saved, tmp_path/"replay-plan.json", mode, "interior-replay")
        replay = _adopt_r4_intersection_plan(reloaded, replay_packet, job_id="interior-replay", **kwargs)
        assert to_dict(reloaded) == saved_document
        assert replay.existing_cap_edges == (edge,) and not replay.interior_contacts
        replay_result = apply_intersections(reloaded, replay, policy=policy)
        assert replay_result.reused and tuple(handle.id for handle in replay_result.joint_edges) == (edge,)
        assert to_dict(reloaded) == saved_document and reloaded.validate_topology() == ()


def _partial_plate_source(case):
    if case == "partition":
        model = GeometryModel()
        a,b,c,d,e,f = model.add_points([(x,y,z) for z in (0,2) for x,y in ((3,-4),(5,0),(3,4))])
        loop = (OrientedEdge(model.add_arc(a,b,c), True), OrientedEdge(model.add_line(c,f), True),
                OrientedEdge(model.add_arc(d,e,f), False), OrientedEdge(model.add_line(a,d), False))
        side = model.add_face_from_loop(loop, surface=Cylinder((0,0,0),(0,0,1),(1,0,0),5,2,-1,2))
        plate = model.add_plate(model.add_points(((4,-8,1),(8,-8,1),(8,8,1),(4,8,1))))
        return model,plate,side,(((4,-3,1),(4,3,1)),)
    if case == "group":
        model,plate,side = model_pair(start=1.7, sweep=-1.7,
            plate_points=((-8,-8,1),(8,-8,1),(8,-1,1),(-8,15,1)))
        return model,plate,side,(((0,5,1),(3,4,1)),((4,3,1),(5,0,1)))
    model,plate,side = model_pair(plate_points=((3,-8,1),(8,-8,1),(8,8,1),(3,8,1)))
    return model,plate,side,(((5,0,1),(3,4,1)),)


@pytest.mark.parametrize("case,mode", [("one_port","exact"), ("partition","topology_certified"), ("group","exact")])
def test_private_partial_plate_transport_retains_port_ids_and_section_group(case, mode, tmp_path):
    source = tmp_path/"source.json"
    saved = tmp_path/"interior.json"
    policy = _policy(mode)
    with active_r4():
        model,plate,side,expected_points = _partial_plate_source(case)
        write_geometry(source,model)
        packet = _worker_packet(source,tmp_path/"partial-plan.json",mode,"partial-create")
        owner = read_geometry(source)
        before = to_dict(owner)
        plan = _adopt_r4_intersection_plan(owner,packet,policy=policy,operands=_operands(owner),
            job_id="partial-create",expected_source_checksum=before["checksum"]["value"])
        assert to_dict(owner)==before and not plan.arrangements
        contacts = plan.interior_contacts
        assert len(contacts)==len(expected_points)
        assert all(type(contact.event) is PartialPlateCapTrace for contact in contacts)
        assert all(contact.event.plate_sides is contacts[0].event.plate_sides for contact in contacts)
        assert all(contact.partitions_plate == (case=="partition") for contact in contacts)

        applied = apply_intersections(owner,plan,policy=policy)
        edges = tuple(handle.id for handle in applied.joint_edges)
        records = tuple(owner.interior_edges[edge] for edge in edges)
        assert tuple(record.vertex_points for record in records)==expected_points
        assert len({vertex for record in records for vertex in record.vertex_ids})==2*len(edges)
        if case=="partition":
            assert len(owner.faces)==3 and plate not in owner.faces
            assert records[0].face_ids==(side,)
        else:
            assert set(owner.faces)=={plate,side}
            assert all(record.face_ids==tuple(sorted((plate,side))) for record in records)
        if case=="group":
            assert records[0].provenance.section_group==records[1].provenance.section_group is not None
        expected = read_geometry(source)
        apply_intersections(expected,plan_intersections(expected,_operands(expected),policy=policy),policy=policy)
        assert to_dict(owner)==to_dict(expected)

        write_geometry(saved,owner)
        restored = read_geometry(saved)
        assert to_dict(restored)==to_dict(owner)
        snapshot = to_dict(restored)
        replay_packet = _worker_packet(saved,tmp_path/"partial-replay.json",mode,"partial-replay")
        kwargs = dict(policy=policy,operands=_operands(restored),job_id="partial-replay",
                      expected_source_checksum=snapshot["checksum"]["value"])
        replay = _adopt_r4_intersection_plan(restored,replay_packet,**kwargs)
        assert replay.existing_cap_edges==edges and not replay.interior_contacts
        if case=="group":
            incomplete = replace(replay,existing_cap_edges=edges[:1])
            incomplete = replace(incomplete,content_checksum=_plan_content(incomplete))
            incomplete_packet = _encode_r4_intersection_plan(incomplete,job_id="partial-replay")
            linked = _adopt_r4_intersection_plan(restored,incomplete_packet,**kwargs)
            with pytest.raises(GeometryError,match="complete group"):
                apply_intersections(restored,linked,policy=policy)
            assert to_dict(restored)==snapshot
        repeat = apply_intersections(restored,replay,policy=policy)
        assert repeat.reused and tuple(h.id for h in repeat.joint_edges)==edges
        assert to_dict(restored)==snapshot and restored.validate_topology()==()


@pytest.mark.parametrize("activate", [experimental_angular_patch, experimental_trim_membership, active_r4])
def test_version_2_declines_owner_adoption_before_decoding_an_active_r4_job(activate):
    model, operands = _plates()
    policy = _policy("exact")
    plan = plan_intersections(model, operands, policy=policy)
    original = to_dict(model)
    job = "ordinary-without-r4"
    packet = encode_intersection_plan(plan, job_id=job)
    kwargs = dict(policy=policy, operands=operands, job_id=job,
                  expected_source_checksum=original["checksum"]["value"])
    assert adopt_intersection_plan(model, packet, **kwargs).content_checksum == plan.content_checksum

    with activate():
        for value in (b"", packet):
            with pytest.raises(PlanAdoptionRefused, match="active R4 plans require the owner process") as refusal:
                adopt_intersection_plan(model, value, **kwargs)
            assert refusal.value.reason == "registry_route"
        with pytest.raises(PlanAdoptionRefused, match="active R4 plans require the owner process"):
            encode_intersection_plan(plan, job_id=job)
    assert to_dict(model) == original


@pytest.mark.parametrize("mode", ["exact", "topology_certified"])
def test_private_cone_graph_transport_preserves_owner_and_replays_saved_edge(mode, tmp_path):
    original, cone, cylinder = _public_pair()
    source = tmp_path / "source.json"
    saved = tmp_path / "cone-graph.json"
    write_geometry(source, original)
    policy = _policy(mode)
    with active_r4():
        owner = read_geometry(source)
        serial = read_geometry(source)
        before = to_dict(owner)
        boundary = definition_checksum(owner.faces[cylinder])
        job = "cone-create"
        packet = _worker_packet(source, tmp_path / "creation-plan.json", mode, job)
        adopted = _adopt_r4_intersection_plan(
            owner, packet, policy=policy, operands=_operands(owner), job_id=job,
            expected_source_checksum=before["checksum"]["value"],
        )
        assert to_dict(owner) == before
        contact, = adopted.cone_interior_contacts
        arrangement, = adopted.arrangements
        assert (contact.cone, contact.cylinder, arrangement.face_id) == (cone, cylinder, cone)
        assert len(arrangement.cells) == 2
        assert _encode_r4_intersection_plan(adopted, job_id=job) == packet
        if mode == "exact":
            invalid = replace(adopted, cone_interior_contacts=(replace(contact, cylinder=cone),))
            with pytest.raises(PlanAdoptionRefused, match="intact cylinder owner"):
                _encode_r4_intersection_plan(invalid, job_id=job)

        direct = plan_intersections(serial, _operands(serial), policy=policy)
        expected_edge, = apply_intersections(serial, direct, policy=policy).joint_edges
        edge, = apply_intersections(owner, adopted, policy=policy).joint_edges
        assert edge.id == expected_edge.id and to_dict(owner) == to_dict(serial)
        record = owner.interior_edges[edge.id]
        assert definition_checksum(owner.faces[cylinder]) == boundary
        assert owner.interior_edges_for_face(cylinder) == (edge.id,)
        assert len(record.provenance.cone_faces) == 2
        assert tuple(sorted(owner.faces_using_edge(edge.id))) == record.provenance.cone_faces
        assert record.vertex_ids[0] != record.vertex_ids[1]
        assert record.endpoint_station_keys[0] != record.endpoint_station_keys[1]

        write_geometry(saved, owner)
        reloaded = read_geometry(saved)
        assert reloaded.interior_edges[edge.id] == record
        saved_document = to_dict(reloaded)
        assert saved_document == to_dict(owner)
        assert reloaded.validate_topology() == ()
        replay_job = "cone-replay"
        replay_packet = _worker_packet(saved, tmp_path / "replay-plan.json", mode, replay_job, sheets=True)
        replay = _adopt_r4_intersection_plan(
            reloaded, replay_packet, policy=policy, operands=_sheet_operands(reloaded), job_id=replay_job,
            expected_source_checksum=saved_document["checksum"]["value"],
        )
        assert replay.existing_cap_edges == (edge.id,) and not replay.arrangements
        outcome = apply_intersections(reloaded, replay, policy=policy)
        assert outcome.reused and tuple(handle.id for handle in outcome.joint_edges) == (edge.id,)
        assert to_dict(reloaded) == saved_document
        assert reloaded.interior_edges[edge.id] == record


@pytest.mark.parametrize("case,mode", [
    ("exact_ruling", "exact"),
    ("algebraic_ruling", "topology_certified"),
    ("algebraic_cap", "exact"),
])
def test_private_skew_transport_preserves_both_branches_and_replays_complete_graph(case, mode, tmp_path):
    if case == "exact_ruling":
        original, first, second = _skew(-1.)
    else:
        original, first, second, _ = _skew_ports(case == "algebraic_cap")
    source = tmp_path / "source.json"
    saved = tmp_path / "skew-graph.json"
    write_geometry(source, original)
    policy = _policy(mode)
    with active_r4():
        owner = read_geometry(source)
        serial = read_geometry(source)
        original_document = to_dict(owner)
        job = "skew-create"
        packet = _worker_packet(source, tmp_path / "creation-plan.json", mode, job)
        plan = _adopt_r4_intersection_plan(
            owner, packet, policy=policy, operands=_operands(owner), job_id=job,
            expected_source_checksum=original_document["checksum"]["value"],
        )
        assert to_dict(owner) == original_document
        contact, = plan.skew_contacts
        assert contact.faces == (first, second) and len(contact.curves) == 2 and not contact.existing
        cuts = [cut for port in contact.ports for cut in port.rulings if type(cut) is AlgebraicCut]
        assert bool(cuts) == (case != "exact_ruling")
        assert any(type(cut.carrier) is RationalConicSpan for cut in cuts) == (case == "algebraic_cap")
        assert _encode_r4_intersection_plan(plan, job_id=job) == packet

        direct = plan_intersections(serial, _operands(serial), policy=policy)
        expected = apply_intersections(serial, direct, policy=policy)
        result = apply_intersections(owner, plan, policy=policy)
        edges = tuple(sorted(owner.interior_edges))
        assert len(edges) == 2 and edges == tuple(sorted(handle.id for handle in result.joint_edges))
        assert result.joint_edges == expected.joint_edges
        assert to_dict(owner) == to_dict(serial) and owner.validate_topology() == ()
        records = tuple(owner.interior_edges[edge] for edge in edges)
        assert all(record.face_ids == (first, second) for record in records)
        assert all(record.vertex_ids[0] != record.vertex_ids[1] and
                   record.endpoint_station_keys[0] != record.endpoint_station_keys[1] for record in records)
        fold, = set(records[0].vertex_ids) & set(records[1].vertex_ids)
        assert not any(owner.faces_using_edge(edge) for edge in owner.edges_using_vertex(fold))
        assert any(type(edge.curve) is AlgebraicTrimSpan for edge in owner.edges.values()) == bool(cuts)

        write_geometry(saved, owner)
        reloaded = read_geometry(saved)
        saved_document = to_dict(reloaded)
        assert saved_document == to_dict(owner)
        assert tuple(reloaded.interior_edges[edge] for edge in edges) == records
        job = "skew-replay"
        replay_packet = _worker_packet(saved, tmp_path / "replay-plan.json", mode, job)
        kwargs = dict(policy=policy, operands=_operands(reloaded), job_id=job,
                      expected_source_checksum=saved_document["checksum"]["value"])
        replay = _adopt_r4_intersection_plan(reloaded, replay_packet, **kwargs)
        replay_contact, = replay.skew_contacts
        assert set(replay_contact.existing) == set(edges)
        assert not replay_contact.ports and not replay.existing_cap_edges
        if case == "exact_ruling":
            partial = replace(replay_contact, curves=replay_contact.curves[:1], existing=replay_contact.existing[:1])
            incomplete = replace(replay, skew_contacts=(partial,))
            incomplete = replace(incomplete, content_checksum=_plan_content(incomplete))
            incomplete_packet = _encode_r4_intersection_plan(incomplete, job_id=job)
            with pytest.raises(PlanAdoptionRefused, match="requires pure live-edge replay") as failure:
                _adopt_r4_intersection_plan(reloaded, incomplete_packet, **kwargs)
            assert failure.value.reason == "registry_route" and to_dict(reloaded) == saved_document
        replayed = apply_intersections(reloaded, replay, policy=policy)
        assert replayed.reused and tuple(sorted(handle.id for handle in replayed.joint_edges)) == edges
        assert to_dict(reloaded) == saved_document and reloaded.validate_topology() == ()


if __name__ == "__main__":
    import os

    source, packet_path, mode, job, *options = sys.argv[1:]
    with active_r4():
        model = read_geometry(source)
        operands = _sheet_operands(model) if options == ["sheets"] else _operands(model)
        plan = plan_intersections(model, operands, policy=_policy(mode))
        Path(packet_path).write_bytes(_encode_r4_intersection_plan(plan, job_id=job))
        print(os.getpid())

