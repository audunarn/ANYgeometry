"""R4 owner decision 91: a model outside the supported input range still saves, exports and loads;
only geometric decisions refuse."""
import json

import numpy as np
import pytest

from anygeometry import EntityRef, r4_query_trim
from anygeometry.automation.planning import plan_commands
from anygeometry.closure import extract_model_closure, model_closure_from_dict, model_closure_to_dict
from anygeometry.editing import copy_entities
from anygeometry.features import builtin_feature_registry
from anygeometry.generators import structural
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.model_transport import capture_model_transfer, restore_model_transfer
from anygeometry.operations import transform
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import (TrimMembershipRefusal, certificate_for, experimental_trim_membership,
                                            persisting_document, trim_membership_enabled)
from anygeometry.serialization import _qualified_model_state, from_dict, read_geometry, to_dict, write_geometry
from anygeometry.tolerance import TolerancePolicy
from anygeometry.volume_cut import BoxVolume, plan_volume_cut
from test_automation_contract import symbolic_plate_batch
from test_r4_cone_trim import frustum
from test_r4_trim_membership import _sector, _sector_with_hole


def _tube():
    model = structural.cylinder(1.0, 2.0)
    return model, min(model.faces)


def _cone_tube():
    model = structural.cone(1.0, 2.0, 2.0)
    return model, min(model.faces)


def _coarse(length):
    return TolerancePolicy(length=length, relative_length=2.0**-72)


CASES = [(build, 2.0**-60, "B3") for build in (_sector, _sector_with_hole, frustum, _tube, _cone_tube)]
CASES += [(_sector, 0.3, "B4"), (frustum, 0.75, "B4")]


def _outside(build, length):
    model, face = build()
    model.set_document_settings(tolerance=_coarse(length))
    return model, face


def _bytes(document):
    return json.dumps(document, sort_keys=True, allow_nan=False)


def _guards(patch):
    from contextlib import ExitStack

    stack = ExitStack()
    if patch:
        stack.enter_context(experimental_angular_patch())
    stack.enter_context(experimental_trim_membership())
    return stack


@pytest.mark.parametrize("patch", [False, True])
@pytest.mark.parametrize("build, length, bound", CASES)
def test_every_persistence_path_works_outside_the_range(tmp_path, build, length, bound, patch):
    model, face = _outside(build, length)
    expected = _bytes(to_dict(model))               # the unguarded document
    with _guards(patch):
        document = to_dict(model)
        assert _bytes(document) == expected
        assert _bytes(to_dict(from_dict(document))) == expected
        for name in ("model.json", "model.json.gz"):
            write_geometry(tmp_path/name, model)
            assert _bytes(to_dict(read_geometry(tmp_path/name))) == expected
        assert _bytes(to_dict(restore_model_transfer(capture_model_transfer(model)))) == expected
        closure = extract_model_closure(model, [EntityRef("face", face)])
        envelope = model_closure_to_dict(closure)
        assert _bytes(model_closure_to_dict(model_closure_from_dict(envelope))) == _bytes(envelope)
        model.restore_topology(model.topology_snapshot())
        assert trim_membership_enabled()


@pytest.mark.parametrize("patch", [False, True])
@pytest.mark.parametrize("build, length, bound", CASES)
def test_saving_leaves_every_geometric_decision_refused(build, length, bound, patch):
    model, face = _outside(build, length)
    with _guards(patch):
        loaded = from_dict(to_dict(model))
        for owner in (model, loaded):
            refusal = f"input_range: {bound}"
            with pytest.raises(TrimMembershipRefusal, match=refusal):
                certificate_for(owner, face)
            with pytest.raises(TrimMembershipRefusal, match=refusal):
                MaterialDomain.from_model(owner, face)
            with pytest.raises(TrimMembershipRefusal, match=refusal):
                owner.face_contains_uv(face, (0.5, 0.5))
            with pytest.raises(TrimMembershipRefusal, match=refusal):
                r4_query_trim.QueryTrim(owner, face).state((4.0, 3.0, 1.0), length)
            assert any(refusal in problem for problem in owner.validate_topology())
            # The query snapshot must not inherit the save's qualification.
            with pytest.raises(ValueError, match=refusal):
                _qualified_model_state(owner)


def test_certified_serialization_still_refuses_outside_the_range():
    """A certificate is a geometric decision, so it is not part of "saving always works"."""
    model, _ = _outside(_sector, 2.0**-60)
    with experimental_trim_membership(), pytest.raises(ValueError, match="input_range: B3|clean strict audit"):
        to_dict(model, certified=True)


def test_saving_keeps_the_r4_validation_of_a_face_inside_the_range(monkeypatch):
    """Only the input range is lifted: any other R4 refusal of a face still stops the save."""
    from anygeometry import r4_periodic_chart

    def refuse(model, face_id, **kwargs):
        raise TrimMembershipRefusal(face_id, "rational_cap_membership", "constructed")

    model, _ = _sector()
    monkeypatch.setattr(r4_periodic_chart, "certificate_for", refuse)
    with experimental_trim_membership(), pytest.raises(ValueError, match="rational_cap_membership"):
        to_dict(model)


def _volume_cut(model):
    plan_volume_cut(model, BoxVolume((-4, -4, -4), (4, 4, 4)))


def _commands(model):
    plan_commands(model, symbolic_plate_batch(model))


@pytest.mark.parametrize("planner", [_volume_cut, _commands])
def test_a_planner_that_serializes_its_input_still_refuses(planner):
    model, _ = _outside(_sector, 2.0**-60)
    with experimental_trim_membership(), pytest.raises(ValueError, match="input_range: B3"):
        planner(model)


def test_a_save_scope_does_not_reach_a_query_a_certificate_or_another_model():
    model, face = _outside(_sector, 2.0**-60)
    other, _ = _outside(_sector, 2.0**-60)
    with experimental_trim_membership(), persisting_document(model):
        assert not model.validate_topology()
        assert any("input_range: B3" in problem for problem in other.validate_topology())
        with pytest.raises(ValueError, match="input_range: B3"):
            _qualified_model_state(model)
        with pytest.raises(ValueError, match="input_range: B3"):
            to_dict(model, certified=True)
        assert not model.validate_topology()
    with experimental_trim_membership(), pytest.raises(ValueError, match="input_range: B3"):
        _qualified_model_state(model)


@pytest.mark.parametrize("edit", [copy_entities, transform])
def test_an_edit_that_extracts_its_selection_still_refuses(edit):
    """Codex r2: the closure that feeds an edit is not an export."""
    model, face = _outside(_sector, 2.0**-60)
    matrix = np.diag([2.0**-12]*3 + [1.0])          # the scaled output would be inside the range
    original = to_dict(model)
    with experimental_trim_membership(), pytest.raises(ValueError, match="input_range: B3"):
        if edit is transform:
            transform(model, matrix, [EntityRef("face", face)])
        else:
            copy_entities(model, [EntityRef("face", face)], matrix=matrix)
    assert to_dict(model) == original


def test_feature_replay_still_refuses():
    """Codex r2: publishing a replayed design is not a load."""
    model, _ = _sector()
    model.features.capture_baseline(model)
    record = model.features.append("geometry.point", parameters={"position": [0.0, 0.0, 9.0]})
    assert model.features.regenerate(model, builtin_feature_registry()).success
    model.features.set_suppressed(record.feature_id)
    model.set_document_settings(tolerance=_coarse(2.0**-60))
    vertices = set(model.vertices)
    with experimental_trim_membership():
        try:
            report = model.features.regenerate(model, builtin_feature_registry())
        except ValueError as error:
            assert "input_range: B3" in str(error)
        else:
            assert not report.success
    assert set(model.vertices) == vertices


def test_a_seam_face_that_only_r4_validates_still_saves():
    """Codex r2: the verdict R4 gave before the range existed is also accepted for a save."""
    from math import atan2

    from test_r4_cylinder_ordering import _sector as seam_sector

    with experimental_trim_membership():
        model, face = seam_sector(seam=True, full_turn=True, native_end_offsets=(atan2(3, 4),)*2)
    model.set_document_settings(tolerance=_coarse(2.0**-50))
    with experimental_trim_membership():
        document = to_dict(model)
        assert _bytes(to_dict(from_dict(document))) == _bytes(document)
        with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
            certificate_for(model, face)


# Owner decisions 94 and 95: an interior-edge record replays its proof on save and load with only the
# supported input range lifted; certified serialization and insert_model keep refusing.

def _capped_sector():
    from test_interior_edges import _add_cap
    from test_r4_cylinder_ordering import _plate
    from test_r4_cylinder_ordering import _sector as cap_sector

    model, side = cap_sector(native_end_offsets=(0, 2**-34))
    edge, _ = _add_cap(model, side, _plate(model, 1))
    return model, side, edge


def _cone_graph():
    from test_r4_cone_interior import _applied_cone_partition

    model, edge, cylinder, proof = _applied_cone_partition(2.0)
    model.add_interior_edge(edge, (cylinder,), proof)
    return model, proof.cone_faces[0], edge


# (fixture, coarse tolerance, bound): B4 lifts the cap sector, B3 the two cone cells of the cone graph.
INTERIOR_CASES = [(_capped_sector, TolerancePolicy(length=0.3, relative_length=2.0**-72), "B4"),
                  (_cone_graph, TolerancePolicy(length=120/2.0**52, relative_length=1e-11), "B3")]


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("build, tolerance, bound", INTERIOR_CASES)
def test_an_interior_edge_record_saves_and_loads_outside_the_range(tmp_path, build, tolerance, bound, guarded):
    from contextlib import nullcontext

    model, face, edge = build()
    inside = to_dict(model)
    original_tolerance = model.tolerance
    model.set_document_settings(tolerance=tolerance)
    with experimental_trim_membership() if guarded else nullcontext():
        document = to_dict(model)
        loaded = from_dict(document)
        assert _bytes(to_dict(loaded)) == _bytes(document)
        assert loaded.interior_edges == model.interior_edges
        write_geometry(tmp_path/"model.json.gz", model)
        assert _bytes(to_dict(read_geometry(tmp_path/"model.json.gz"))) == _bytes(document)
        assert _bytes(to_dict(restore_model_transfer(capture_model_transfer(model)))) == _bytes(document)
        model.restore_topology(model.topology_snapshot())
        # Back inside the range, the loaded model saves the bytes it saved before (two settings edits later).
        loaded.set_document_settings(tolerance=original_tolerance)
        back = to_dict(loaded)
        assert back["revision"] == inside["revision"] + 2
        assert _bytes({**back, "revision": None, "checksum": None}) == _bytes({**inside, "revision": None,
                                                                               "checksum": None})
        model.set_document_settings(tolerance=original_tolerance)
        assert _bytes(to_dict(model)) == _bytes(back)
        model.set_document_settings(tolerance=tolerance)
    # Every geometric decision on the out-of-range model still refuses.
    refusal = f"input_range: {bound}"
    for owner in (model, from_dict(document)):
        with experimental_trim_membership():
            with pytest.raises(TrimMembershipRefusal, match=refusal):
                certificate_for(owner, face)
            assert any(refusal in problem for problem in owner.validate_topology())
            with pytest.raises(ValueError, match=refusal):
                _qualified_model_state(owner)
            with pytest.raises(ValueError, match=f"{refusal}|clean strict audit"):
                to_dict(owner, certified=True)


def test_an_interior_edge_record_wrong_for_another_reason_still_refuses():
    from contextlib import nullcontext
    from copy import deepcopy
    from dataclasses import replace
    from fractions import Fraction as F

    from anygeometry.serialization import _checksum

    model, _, edge = _capped_sector()
    model.set_document_settings(tolerance=TolerancePolicy(length=0.3, relative_length=2.0**-72))
    document = to_dict(model)
    changed = deepcopy(document)
    changed["interior_edges"][0]["provenance"]["endpoints"][0]["ruling"]["parameter"] = "1/3"
    changed["checksum"] = _checksum(changed)
    for guarded in (False, True):
        with experimental_trim_membership() if guarded else nullcontext():
            with pytest.raises(ValueError, match="original ruling"):
                from_dict(changed)
    # The same wrong record held in memory refuses the save.
    record = model.interior_edges[edge]
    proof = record.provenance
    station = proof.endpoint_stations[0]
    wrong = replace(proof, endpoint_stations=(replace(station, ruling=replace(station.ruling, parameter=F(1, 3))),
                                              *proof.endpoint_stations[1:]))
    model._interior_edges[edge] = replace(record, provenance=wrong)        # noqa: SLF001
    for guarded in (False, True):
        with experimental_trim_membership() if guarded else nullcontext():
            with pytest.raises(ValueError, match="original ruling"):
                to_dict(model)
    # A record whose source tolerance the model no longer allows is not an input-range question either.
    model, _, _ = _capped_sector()
    model.set_document_settings(tolerance=TolerancePolicy(length=2.0**-60, relative_length=2.0**-72))
    for guarded in (False, True):
        with experimental_trim_membership() if guarded else nullcontext():
            with pytest.raises(ValueError, match="tolerance exceeds"):
                to_dict(model)


def test_insert_model_of_an_out_of_range_source_still_refuses():
    """Decision 95: inserting is an edit of the destination, not a save."""
    from anygeometry import GeometryModel

    model, _ = _outside(_sector, 2.0**-60)
    destination = GeometryModel()
    before = to_dict(destination)
    with experimental_trim_membership(), pytest.raises(ValueError, match="input_range: B3"):
        destination.insert_model(model)
    assert to_dict(destination) == before
    capped, _, _ = _capped_sector()
    capped.set_document_settings(tolerance=TolerancePolicy(length=0.3, relative_length=2.0**-72))
    with experimental_trim_membership(), pytest.raises(ValueError, match="cannot remap"):
        destination.insert_model(capped)
    assert to_dict(destination) == before
