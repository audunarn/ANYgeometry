"""R4 owner decision 96 (follow-up of decisions 91, 94, 95): feature replay is a geometric operation.

Regeneration consumes the live model, so a cylinder or cone face outside the supported input range refuses
it, typed, before any executor runs, on every replay path (incremental, detached staging, full). Saving the
model still works, also from a change hook that a replay or plan publication notifies.
"""
import json

import pytest

from anygeometry import EntityRef, GeometryModel
from anygeometry import batch_intersections as bi
from anygeometry.features import FeatureExecution, builtin_feature_registry
from anygeometry.r4_trim_membership import TrimMembershipRefusal, deciding_document, experimental_trim_membership
from anygeometry.serialization import to_dict
from anygeometry.tolerance import TolerancePolicy
from test_r4_cone_trim import frustum
from test_r4_trim_membership import _sector

TIGHT = TolerancePolicy(length=2.0**-60, relative_length=2.0**-72)
COARSE = TolerancePolicy(length=0.3, relative_length=2.0**-72)          # B4 for the sector (height 2)


def _bytes(document):
    return json.dumps(document, sort_keys=True, allow_nan=False)


def _remove_supported_faces(calls):
    """A registered executor that consumes the out-of-range face through public API: it removes it."""

    def execute(geometry, feature, inputs):
        calls.append(feature.feature_id)
        for face_id in [f for f, face in geometry.faces.items() if face.surface is not None]:
            geometry.remove_face(face_id)
        return FeatureExecution({"vertex": EntityRef("vertex", min(geometry.vertices))})

    return execute


def _materialized(build):
    model, face = build()
    model.features.capture_baseline(model)
    model.features.append("geometry.point", parameters={"position": [0.0, 0.0, 9.0]})
    assert model.features.regenerate(model, builtin_feature_registry()).success
    return model, face


def _incremental(build, mode, calls):
    model, face = _materialized(build)
    registry = builtin_feature_registry()
    registry.register("test.consume", _remove_supported_faces(calls), replay_mode=mode)
    model.features.append("test.consume")
    return model, registry


def _full(build, mode, calls):
    model, face = build()
    model.features.capture_baseline(model)
    registry = builtin_feature_registry()
    registry.register("test.consume", _remove_supported_faces(calls), replay_mode=mode)
    model.features.append("test.consume")
    return model, registry


def _regenerate(model, registry):
    return model.features.regenerate(model, registry)


def _detached(model, registry):
    record = model.features.records[-1] if hasattr(model.features, "records") else None
    ids = () if record is None else (record.feature_id,)
    return model.regenerate_features_detached(registry, appended_feature_ids=ids)


PATHS = [(_incremental, "mutating", _regenerate), (_incremental, "additive", _regenerate),
         (_incremental, "additive", _detached), (_full, None, _regenerate)]
OUTSIDE = [(_sector, TIGHT, "B3"), (_sector, COARSE, "B4"), (frustum, TIGHT, "B3")]


@pytest.mark.parametrize("build, tolerance, bound", OUTSIDE)
@pytest.mark.parametrize("setup, mode, run", PATHS)
def test_replay_refuses_an_out_of_range_input_before_any_executor_runs(setup, mode, run, build, tolerance, bound):
    """Codex r3: the replay consumed the out-of-range input and committed the now in-range result."""
    calls = []
    model, registry = setup(build, mode, calls)
    model.set_document_settings(tolerance=tolerance)
    with experimental_trim_membership():
        # (The unregistered test kind keeps the feature history out of a plain save.)
        before = _bytes(to_dict(model, include_features=False)), model.revision
        with pytest.raises(TrimMembershipRefusal, match=f"input_range: {bound}"):
            run(model, registry)
        assert calls == []
        # Saving still works, and nothing was committed.
        assert (_bytes(to_dict(model, include_features=False)), model.revision) == before


@pytest.mark.parametrize("setup, mode, run", PATHS)
def test_replay_of_an_in_range_model_is_unchanged(setup, mode, run):
    """The same executor on the same model inside the range commits, with and without trim membership."""
    for guarded in (False, True):
        calls = []
        model, registry = setup(_sector, mode, calls)
        if guarded:
            with experimental_trim_membership():
                report = run(model, registry)
        else:
            report = run(model, registry)
        assert report.success and calls
        assert all(face.surface is None for face in model.faces.values())


@pytest.mark.parametrize("setup, mode, run", PATHS)
def test_replay_without_trim_membership_is_unchanged_outside_the_range(setup, mode, run):
    calls = []
    model, registry = setup(_sector, mode, calls)
    model.set_document_settings(tolerance=TIGHT)
    assert run(model, registry).success and calls


# A change hook is caller code that runs after the commit: a save it makes is an ordinary save (decision 91).

def _outside_document():
    other, _ = _sector()
    other.set_document_settings(tolerance=TIGHT)
    return other, _bytes(to_dict(other))


def _saving_hook(other, saved):
    def hook(change_set):
        try:
            saved.append(_bytes(to_dict(other)))
        except Exception as error:                  # hooks swallow exceptions; record the refusal
            saved.append(error)
    return hook


def _replay_suppression(model):
    record = model.features.append("geometry.point", parameters={"position": [0.0, 0.0, 9.0]})
    assert model.features.regenerate(model, builtin_feature_registry()).success
    model.features.set_suppressed(record.feature_id)
    return model.features.regenerate(model, builtin_feature_registry())


def _replay_full(model):
    model.features.append("geometry.point", parameters={"position": [0.0, 0.0, 9.0]})
    return model.features.regenerate(model, builtin_feature_registry())


def _published_snapshot(model):
    candidate = model.clone(include_features=False)
    candidate.add_point(7.0, 7.0, 7.0)
    with deciding_document():                       # as the plan publications do
        model.restore_topology(candidate.topology_snapshot())


@pytest.mark.parametrize("publish", [_replay_suppression, _replay_full, _published_snapshot])
def test_a_change_hook_saves_an_out_of_range_model_during_a_publication(publish):
    """Codex r3: the publication's decision scope leaked into the hooks it notifies."""
    model, _ = _sector()
    model.features.capture_baseline(model)
    other, expected = _outside_document()
    saved = []
    with experimental_trim_membership():
        model.add_change_hook(_saving_hook(other, saved))
        result = publish(model)
        assert result is None or result.success
        assert saved and all(item == expected for item in saved), saved
        # A geometric decision in a hook still refuses.
        with pytest.raises(ValueError, match="input_range: B3"):
            to_dict(other, certified=True)


def test_a_change_hook_saves_during_a_certified_intersection_publication():
    """The state-T publication notifies its hooks itself (batch_intersections._publish_topology)."""
    from test_seam_policy_route import TRS, _l_joint

    model, faces = _l_joint()
    plan = bi.plan_intersections(model, faces, policy=TRS)
    other, expected = _outside_document()
    saved = []
    with experimental_trim_membership():
        model.add_change_hook(_saving_hook(other, saved))
        applied = bi.apply_intersections(model, plan, policy=TRS)
    assert type(applied) is bi.TopologyCertifiedApplication
    assert saved and all(item == expected for item in saved), saved


def test_a_hook_does_not_lift_the_range_for_a_decision_of_its_own():
    """Neutral scope, not a save scope: a certificate in a hook still refuses outside the range."""
    model = GeometryModel()
    other, _ = _sector()                            # not saved before: no cached qualification
    other.set_document_settings(tolerance=TIGHT)
    results = []

    def hook(change_set):
        try:
            _qualified(other)
        except ValueError as error:
            results.append(str(error))

    def _qualified(target):
        from anygeometry.serialization import _qualified_model_state
        return _qualified_model_state(target)

    with experimental_trim_membership():
        model.add_change_hook(hook)
        with deciding_document():
            model.add_point(1.0, 2.0, 3.0)
    assert results and "input_range: B3" in results[0]
