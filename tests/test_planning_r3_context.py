"""Source-station identities are local to explicitly opted-in serial geometry."""
import contextvars

import pytest

from anygeometry import GeometryModel, batch_intersections, material_arrangement, r3_source_stations as r3
from anygeometry import _planning_manifest as manifest, _planning_threads as threads
from anygeometry._planning_executor import PlannerSourceChanged
from anygeometry._planning_qualification import QualificationDecline
from anygeometry._planning_values import decode_value, encode_value
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.material_arrangement import ArrangementPath, SourceStationPath


def bind():
    checks = manifest._RetainedChecks()
    manifest._bind_inactive_r3_context(checks)
    return checks


def test_dormant_capture_and_active_context(monkeypatch):
    monkeypatch.setenv(threads.THREADS_ENVIRONMENT, "2")
    model, policy = GeometryModel(), IntersectionBatchPolicy()
    captured = manifest.capture_loaded_manifest()
    stages = threads.thread_stages(model, policy, "exact", None)
    assert stages is not None
    with r3.experimental_source_station_identity():
        with pytest.raises(QualificationDecline, match="active R3"):
            manifest.capture_loaded_manifest()
        with pytest.raises(PlannerSourceChanged):
            captured.verify()
        assert threads.thread_stages(model, policy, "exact", None) is None
        with pytest.raises(threads._NotAudited, match="source-station state changed"):
            stages.run("face", (), lambda *_: pytest.fail("worker ran"))
    captured.verify()


def test_explicit_false_binding_declines_even_when_reader_is_false():
    checks = bind()
    token = r3._ACTIVE.set(False)
    try:
        assert r3.enabled() is False
        with pytest.raises(QualificationDecline, match="active R3"):
            bind()
        with pytest.raises(QualificationDecline, match="active R3"):
            checks.verify()
    finally:
        r3._ACTIVE.reset(token)
    checks.verify()


@pytest.mark.parametrize("owner,name", [
    ("package","r3_source_stations"), ("batch","r3_source_stations"), ("material","r3"),
    ("feature","enabled"), ("feature","_ACTIVE"), ("feature","_REGISTERED_CONTEXT"),
])
def test_module_reader_and_context_rebindings_decline(owner, name, monkeypatch):
    import anygeometry
    checks = bind()
    module = {"package":anygeometry, "batch":batch_intersections, "material":material_arrangement, "feature":r3}[owner]
    replacement = (contextvars.ContextVar("r3_source_station_identity", default=False)
                   if name in ("_ACTIVE","_REGISTERED_CONTEXT") else (lambda: True))
    monkeypatch.setattr(module, name, replacement)
    with pytest.raises(QualificationDecline):
        bind()
    with pytest.raises(QualificationDecline):
        checks.verify()


def test_rebound_context_cannot_mask_active_original(monkeypatch):
    with r3.experimental_source_station_identity():
        monkeypatch.setattr(r3, "_ACTIVE", contextvars.ContextVar("r3_source_station_identity", default=False))
        assert not r3.enabled()
        with pytest.raises(QualificationDecline, match="ContextVar"):
            bind()


def test_reader_code_drift_before_and_after_capture(monkeypatch):
    checks = bind()
    monkeypatch.setattr(r3.enabled, "__code__", (lambda: True).__code__)
    with pytest.raises(QualificationDecline):
        bind()
    with pytest.raises(QualificationDecline):
        checks.verify()


@pytest.mark.parametrize("codec", [None,"v2"])
def test_transient_records_decline_in_both_wire_formats(codec):
    from anygeometry.r4_child_support import StripSource
    curve = LinePath((0.,0.,0.),(1.,1.,1.))
    plain = ArrangementPath(curve, source_edge=8)
    start, end = r3.Station.on_curve(curve,0), r3.Station.on_curve(curve,1)
    proof = r3.ParameterSource(curve)
    marked = r3.bound_path(plain, curve, start, end, parameter_source=proof)
    assert type(marked) is SourceStationPath
    for value in (start, proof, marked, StripSource(None,{},(),{},None,((start,end),))):
        with pytest.raises(QualificationDecline):
            encode_value(value, codec=codec)
    packet = encode_value(plain, codec=codec)
    assert type(decode_value(packet, codec=codec)) is ArrangementPath
    stage = threads.ThreadStages(2)
    stage.admit_face_inputs({1:(plain,)},{})
    with pytest.raises(threads._NotAudited):
        stage.admit_face_inputs({1:(marked,)},{})
