from types import MappingProxyType

import pytest

from anygeometry import GeometryModel
from anygeometry._planning_model_state import declarative_state
from anygeometry._planning_qualification import QualificationDecline
from anygeometry._planning_values import decode_value, encode_value, value_codec_contract
from anygeometry.material_arrangement import ArrangementPath


def test_empty_interior_state_checks_view_backing():
    model = GeometryModel()
    declarative_state(model)
    model._interior_edges_view = MappingProxyType({})
    with pytest.raises(QualificationDecline, match="public view backing"):
        declarative_state(model)


@pytest.mark.parametrize("name", ["_interior_edges", "_interior_face_edges"])
def test_unqualified_nonempty_interior_state_refuses(name):
    model = GeometryModel()
    getattr(model, name)[1] = object()
    with pytest.raises(QualificationDecline, match="interior edge state"):
        declarative_state(model)


def test_legacy_arrangement_path_packet_and_event_refusal():
    value_codec_contract()
    path = ArrangementPath(None)
    packet = encode_value(path)
    assert [row[0] for row in packet[3]] == [
        "curve", "source_edge", "owners", "decomposition", "member_ids",
    ]
    assert decode_value(packet).event is None
    for codec in (None, "v2"):
        with pytest.raises(QualificationDecline, match="arrangement path event"):
            encode_value(ArrangementPath(None, event=object()), codec=codec)


@pytest.mark.parametrize("mode", ["angular", "trim"])
def test_experimental_mode_refuses_capture_and_recheck(mode):
    from anygeometry import _planning_manifest as manifest
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_trim_membership import experimental_trim_membership
    factory = experimental_angular_patch if mode == "angular" else experimental_trim_membership
    captured = manifest._RetainedChecks()
    manifest._bind_inactive_r4_context(captured)
    with factory():
        with pytest.raises(QualificationDecline, match="active R4 context"):
            manifest.capture_callable_manifest((), role="common")
        with pytest.raises(QualificationDecline, match="active R4 context"):
            captured.verify()
    captured.verify()


@pytest.mark.parametrize("role", ["host", "constructor"])
def test_registered_model_validation_includes_interior_edge_check(role):
    from anygeometry import _planning_manifest as manifest
    edge = ("anygeometry.model.GeometryModel.validate_topology", "self", "_validate_interior_edges")
    assert edge in manifest._ROLE_MODEL_CALLER_EDGES[role]
    assert edge[2] in manifest.operation_methods(GeometryModel, role)


def test_worker_rejects_interior_payload_before_geometry_decode(monkeypatch):
    from anygeometry import serialization
    from anygeometry._planning_executor import freeze_model, unpack, pack, thaw_model
    packet = unpack(freeze_model(GeometryModel()), "model")
    packet["document"]["interior_edges"] = []
    monkeypatch.setattr(serialization, "from_dict", lambda *_: pytest.fail("unexpected geometry decode"))
    with pytest.raises(QualificationDecline, match="interior edge documents"):
        thaw_model(pack(packet, "model"))


def test_cap_annotations_preserve_resolved_literal_types():
    from typing import Literal, get_type_hints
    from anygeometry.r4_generated_event import CapEndpoint
    hints = get_type_hints(CapEndpoint)
    assert hints["kind"] == Literal["authored_ruling", "native"]
    assert hints["membership"] == Literal["Interior", "Boundary"]


def test_real_dormant_capture_and_context_drift(monkeypatch):
    from anygeometry import _planning_document_scope as scope, _planning_manifest as manifest, interior_edges
    from anygeometry._planning_executor import PlannerSourceChanged
    from anygeometry.r4_angular_patch import experimental_angular_patch
    captured = manifest.capture_loaded_manifest()
    assert captured.wire["workload"]["kind"] == "package-numerical-v1"
    assert captured.nodes < 100000
    admitted = captured.roles["constructor"]._reference_tokens
    assert any("qualified-interior-document-exclusion" in row for row in admitted)
    captured.verify()
    scope._run_without_interior(captured.verify)
    with monkeypatch.context() as patch:
        patch.setattr(interior_edges,"require_serial_interior_documents",lambda: None)
        with pytest.raises(PlannerSourceChanged,match="interior"):
            captured.verify()
    captured.verify()
    with experimental_angular_patch():
        with pytest.raises(PlannerSourceChanged):
            captured.verify()


@pytest.mark.parametrize("module_name,reader", [
    ("r4_trim_membership", "trim_membership_enabled"),
    ("r4_angular_patch", "angular_patch_enabled"),
    ("analytic_supports", "angular_patch_enabled"),
    ("quadric_supports", "angular_patch_enabled"),
])
def test_dormant_capture_binds_original_context_readers(module_name, reader, monkeypatch):
    import importlib
    from anygeometry import _planning_manifest as manifest

    module = importlib.import_module("anygeometry." + module_name)
    retained = manifest._RetainedChecks()
    manifest._bind_inactive_r4_context(retained)
    monkeypatch.setattr(module, reader, lambda: True)
    with pytest.raises(QualificationDecline):
        manifest._bind_inactive_r4_context(manifest._RetainedChecks())
    with pytest.raises(QualificationDecline):
        retained.verify()


def test_junction_plan_record_refuses_legacy_wire():
    from anygeometry.material_arrangement import MaterialArrangement
    from anygeometry.r4_member_decomposition import MemberJunctionArrangement

    plain = MaterialArrangement(1, (), (), 0.)
    rooted = MemberJunctionArrangement(1, (), (), 0., root_edge=3, root_node=2)
    for codec in (None, "v2"):
        packet = encode_value(plain, codec=codec)
        assert type(decode_value(packet, codec=codec)) is MaterialArrangement
        with pytest.raises(QualificationDecline):
            encode_value(rooted, codec=codec)


def test_dormant_capture_rejects_replaced_reader_body(monkeypatch):
    from anygeometry import _planning_manifest as manifest, r4_trim_membership

    retained = manifest._RetainedChecks()
    manifest._bind_inactive_r4_context(retained)
    reader = r4_trim_membership.trim_membership_enabled
    monkeypatch.setattr(reader, "__code__", (lambda: True).__code__)
    with pytest.raises(QualificationDecline, match="live code"):
        manifest._bind_inactive_r4_context(manifest._RetainedChecks())
    with pytest.raises(QualificationDecline):
        retained.verify()


def test_dormant_orthogonal_entry_retains_its_inactive_guard(monkeypatch):
    from anygeometry import _planning_manifest as manifest, r4_orthogonal_cuts
    from anygeometry._planning_executor import PlannerSourceChanged

    roots=(r4_orthogonal_cuts.arrange_cuts,)
    captured=manifest.capture_callable_manifest(roots,role="common")
    captured.verify()
    monkeypatch.setattr(r4_orthogonal_cuts,"trim_membership_enabled",lambda: True)
    with pytest.raises(PlannerSourceChanged,match="trim_membership_enabled"):
        captured.verify()
    with pytest.raises(QualificationDecline,match="dormant R4 guard binding"):
        manifest.capture_callable_manifest(roots,role="common")



def test_qualified_document_guard_blocks_the_entire_interior_codec_and_restores_scope():
    from anygeometry import interior_edges
    from anygeometry import _planning_document_scope as scope

    entries = (
        (interior_edges.bind_interior_edge,(None,None,None,None)),
        (interior_edges.validate_interior_edges,(None,)),
        (interior_edges.interior_edge_document,(None,)),
        (interior_edges.decode_interior_edges,(None,None)),
    )
    for entry,args in entries:
        with pytest.raises(QualificationDecline,match="outside qualified planner documents"):
            scope._run_without_interior(entry,*args)
        assert scope._NO_INTERIOR.get() is False
    scope.require_serial_interior_documents()


def test_ordinary_codec_captures_do_not_receive_qualified_exclusion():
    from anygeometry import _planning_manifest as manifest, interior_edges

    captured = manifest.capture_callable_manifest((interior_edges.interior_edge_document,),role="constructor")
    assert not any("qualified-interior-document-exclusion" in row for row in captured._reference_tokens)
    captured.verify()


def test_qualified_public_document_and_host_roots_enter_scope(monkeypatch):
    from anygeometry import _planning_document_scope as scope, batch_intersections, serialization
    from anygeometry._planning_executor import freeze_model,thaw_model

    model = GeometryModel()
    before = serialization.to_dict(model)
    original = serialization.to_dict
    scopes = []
    def trace(model,*args,**kwargs):
        scopes.append(scope._NO_INTERIOR.get())
        return original(model,*args,**kwargs)
    monkeypatch.setattr(serialization,"to_dict",trace)
    assert original(thaw_model(freeze_model(model))) == before
    # Batch keeps its direct import of the ordinary codec, independently of
    # the transport wrapper. The qualified host root must establish scope too.
    monkeypatch.setattr(batch_intersections,"to_dict",trace)
    plan = scope._plan_intersections(model,(),policy="connect")
    assert not plan.arrangements
    assert scopes == [True,True,True,True]
    assert scope._NO_INTERIOR.get() is False


def test_qualified_transport_refuses_a_valid_interior_graph_document_and_serial_reloads_it():
    from anygeometry import from_dict,to_dict
    from anygeometry._planning_executor import freeze_model, pack, thaw_model
    from test_r4_cone_interior import _applied_cone_partition

    model,edge,owner,proof = _applied_cone_partition(2.)
    record = model.add_interior_edge(edge,(owner,),proof)
    document = to_dict(model)
    assert document["version"] == 13
    with pytest.raises(QualificationDecline):
        freeze_model(model)
    packet = pack({"document":document,"extension_record":{"present":False,"sha256":None}},"model")
    with pytest.raises(QualificationDecline,match="interior edge documents"):
        thaw_model(packet)
    loaded = from_dict(document)
    assert loaded.interior_edges[edge] == record
    assert to_dict(loaded)["checksum"] == document["checksum"]


def test_scoped_host_plans_exact_geometry_without_constructing_topology_route(monkeypatch):
    from anygeometry import _planning_document_scope as scope, batch_intersections, to_dict
    from anygeometry._planning_qualification import QualificationDecline
    from test_plan_adoption import _plates

    model, faces = _plates()
    policy = batch_intersections.IntersectionBatchPolicy(planning_mode="exact", seam_policy="ring_split")
    expected = batch_intersections._plan_intersections(model, faces, policy=policy, _seam_policy="ring_split")
    assert expected.arrangements
    before = to_dict(model)

    def fail_if_called(*args, **kwargs):
        pytest.fail("the qualified host entered the topology-certified planner")

    monkeypatch.setattr(batch_intersections, "_TopologyRoute", fail_if_called)
    observed = scope._plan_intersections(model, faces, policy=policy, _seam_policy="ring_split")
    assert observed.content_checksum == expected.content_checksum
    assert observed.policy == expected.policy
    with pytest.raises(QualificationDecline, match="requires exact planning"):
        scope._plan_intersections(model, faces, policy=policy, _planning_mode="topology_certified")
    assert to_dict(model) == before


def test_retained_host_manifest_rejects_replaced_exact_helper(monkeypatch):
    from anygeometry import _planning_manifest as manifest, batch_intersections
    from anygeometry._planning_executor import PlannerSourceChanged

    captured = manifest.capture_loaded_manifest()
    captured.verify()
    monkeypatch.setattr(batch_intersections, "_plan_exact_intersections", lambda *args, **kwargs: None)
    with pytest.raises(PlannerSourceChanged, match="_plan_exact_intersections"):
        captured.verify()
