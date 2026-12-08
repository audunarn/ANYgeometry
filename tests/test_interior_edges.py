"""Persistent interior incidence, source replay, and transactional ownership controls."""
from copy import deepcopy
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

from anygeometry import GeometryError, GeometryModel, from_dict, to_dict
from anygeometry.curves import Straight
from anygeometry.exact_predicates import exact_vector
from anygeometry.interior_edges import cap_edge_provenance
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.serialization import _checksum, required_version
from test_r4_cylinder_ordering import _bound_trace, _plate, _sector


def _add_cap(model, side, plate, *, owners=None, register=True):
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, side)
        path = _bound_trace(model, plate, domain, model.tolerance.length)
    rulings = []
    for end in path.event.endpoints:
        if end.kind == "native":
            rulings.append(None)
            continue
        for use in model.faces[side].loop:
            edge = model.edges[use.edge]
            a,b = (exact_vector(model.vertex_position(i)) for i in (edge.start,edge.end))
            if type(edge.curve) is not Straight or a[:2] != end.authored_vertex[:2]:
                continue
            parameter = (end.authored_vertex[2]-a[2])/(b[2]-a[2])
            rulings.append(SimpleNamespace(edge_id=edge.id, parameter=parameter, world=end.authored_vertex,
                                           start_world=a, end_world=b))
            break
        else:
            pytest.fail("fixture could not determine the exact source ruling")
    proof = cap_edge_provenance(path.event, domain.support, tuple(rulings))
    endpoints = model.add_points(tuple(path.curve.evaluate(t) for t in (0.,1.)))
    edge = model.add_curve(*endpoints, path.curve)
    if register:
        model.add_interior_edge(edge, owners or (plate,side), proof)
    return edge, proof


def _resign(document):
    document["checksum"] = _checksum(document)
    return document


def test_v9_exact_source_round_trip_and_transaction_snapshot():
    model, side = _sector(native_end_offsets=(0, 2**-34))
    plate = _plate(model,1)
    old = to_dict(model)
    assert old["version"] == 5 and "interior_edges" not in old
    assert to_dict(from_dict(old)) == old
    edge, _ = _add_cap(model, side, plate)
    document = to_dict(model)
    assert document["version"] == required_version(document) == 9
    loaded = from_dict(document)
    assert to_dict(loaded) == document
    expected = model.interior_edges[edge]
    assert loaded.interior_edges[edge] == expected
    assert loaded.interior_edges_for_face(side) == loaded.interior_edges_for_face(plate) == (edge,)
    assert loaded.faces_using_interior_edge(edge) == tuple(sorted((side,plate)))
    assert loaded.faces_using_edge(edge) == [] and loaded.coedges_using_edge(edge) == ()
    assert expected.endpoint_station_keys[0][0] == "authored"
    assert expected.endpoint_station_keys[1][0] == "native"
    other = GeometryModel()
    other.restore_topology(model.topology_snapshot())
    assert other.interior_edges[edge] == expected and other.validate_topology() == ()
    with pytest.raises(TypeError):
        other.interior_edges[edge] = None
    before = to_dict(loaded)
    with pytest.raises(RuntimeError, match="rollback"):
        with loaded.transaction():
            loaded.remove_interior_edge(edge)
            raise RuntimeError("rollback")
    assert to_dict(loaded) == before
    with pytest.raises(GeometryError, match="distinct live endpoint IDs"):
        loaded.remove_edge(edge)
    assert to_dict(loaded) == before
    empty = GeometryModel()
    before_insert = to_dict(empty)
    with pytest.raises(GeometryError, match="cannot remap"):
        empty.insert_model(loaded)
    assert to_dict(empty) == before_insert


def test_rehashed_corrupt_source_binding_is_rejected():
    model, side = _sector(native_end_offsets=(0,2**-34))
    plate = _plate(model,1)
    unrelated = _plate(model,1)
    edge, _ = _add_cap(model, side, plate)
    document = to_dict(model)
    changed = deepcopy(document)
    changed["interior_edges"][0]["provenance"]["endpoints"][0]["ruling"]["parameter"] = "1/3"
    with pytest.raises(GeometryError, match="original ruling"):
        from_dict(_resign(changed))
    changed = deepcopy(document)
    changed["interior_edges"][0]["face_ids"] = sorted((side,unrelated))
    with pytest.raises(GeometryError, match="unrelated"):
        from_dict(_resign(changed))
    changed = deepcopy(document)
    changed["interior_edges"][0]["face_ids"] = sorted((side,10000))
    with pytest.raises(GeometryError, match="missing face"):
        from_dict(_resign(changed))
    changed = deepcopy(document)
    del changed["interior_edges"]
    with pytest.raises(GeometryError, match="interior_edges"):
        from_dict(_resign(changed))
    changed = deepcopy(document)
    changed["interior_edges"][0]["provenance"]["tolerance"] = "100"
    with pytest.raises(GeometryError, match="tolerance exceeds"):
        from_dict(_resign(changed))
    assert model.interior_edges[edge].face_ids == tuple(sorted((side,plate)))


def test_original_ruling_replays_after_exact_boundary_segmentation():
    model, side = _sector(native_end_offsets=(0,2**-34))
    plate = _plate(model,1)
    edge, proof = _add_cap(model, side, plate, register=False)
    source = proof.endpoint_stations[0].ruling.edge_id
    model.split_edge(source, .25)
    assert source not in model.edges and len(model.faces[side].loop) == 5
    expected = model.add_interior_edge(edge, (side,plate), proof)
    loaded = from_dict(to_dict(model))
    assert loaded.interior_edges[edge] == expected
    assert expected.endpoint_station_keys[0] == ("authored", source, F(1,2))


def test_native_station_ids_are_bijective_even_when_xyz_equal():
    gap = 2**-34
    model, first_side = _sector(native_end_offsets=(gap,gap))
    other, _ = _sector(native_end_offsets=(gap,gap))
    insertion = model.insert_model(other)
    second_side = max(model.faces)
    assert insertion is not None and second_side != first_side
    plate = _plate(model,1)
    first, _ = _add_cap(model, first_side, plate)
    second, proof = _add_cap(model, second_side, plate)
    first_record, second_record = (model.interior_edges[edge] for edge in (first,second))
    assert first_record.vertex_points == second_record.vertex_points
    assert first_record.endpoint_station_keys != second_record.endpoint_station_keys
    doc = to_dict(model)
    raw_second = next(item for item in doc["interior_edges"] if item["edge_id"] == second)
    raw_edge = next(item for item in doc["edges"] if item["id"] == second)
    raw_second["vertex_ids"][0] = raw_edge["start"] = first_record.vertex_ids[0]
    with pytest.raises(GeometryError, match="distinct exact source stations"):
        from_dict(_resign(doc))

    extra, _ = _add_cap(model, second_side, plate, register=False)
    before = to_dict(model)
    with pytest.raises(GeometryError, match="multiple vertex IDs"):
        model.add_interior_edge(extra, (second_side,plate), proof)
    assert to_dict(model) == before
