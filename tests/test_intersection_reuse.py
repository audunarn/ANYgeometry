"""``plan_intersections(..., reuse=store)``: the plan or refusal of a call without the store, never an older one."""
import ast
import contextvars
from dataclasses import fields, replace
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID
import warnings

import numpy as np
import pytest

import anygeometry
from anygeometry import (GeometryError, GeometryModel, IntersectionReuse, IntersectionReuseRefused, OrientedEdge, Plane,
                         TolerancePolicy, apply_intersections, from_dict, plan_intersections, to_dict)
from anygeometry import intersection_reuse as reuse
from anygeometry import material_arrangement
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.generators import cone, cylinder
from anygeometry.plan_adoption import PlanAdoptionRefused, encode_intersection_plan
from _exact_plan_comparison import exact_projection

SRC = Path(anygeometry.__file__).resolve().parent


# ---------------------------------------------------------------------------------------------- models and edits

def _plate(model, *points):
    return model.add_plate(model.add_points(points))


def _beam(model, *points):
    ends = model.add_points(points)
    return model.add_member([model.add_line(a, b) for a, b in zip(ends, ends[1:])])


def _operands(model):
    return (*(model.handle("face", f) for f in model.faces), *(model.handle("member", m) for m in model.members))


def _panel():
    """A deck with a hole and a curved side, two crossing webs, a far plate, and beams on, through and off them."""
    model = GeometryModel()
    a, b, c, d, via = model.add_points(((0, 0, 0), (8, 0, 0), (8, 5, 0), (0, 5, 0), (9, 2.5, 0)))
    deck = model.add_face([model.add_line(a, b), model.add_arc(b, via, c), model.add_line(c, d), model.add_line(d, a)],
                          surface=Plane((0, 0, 0), (8, 0, 0), (0, 5, 0)))
    hole = tuple(OrientedEdge(edge, True) for edge in model.add_polyline(
        model.add_points(((5, 1, 0), (5, 2, 0), (6, 2, 0), (6, 1, 0))), close=True))
    with model.transaction():
        model._put_entity("face", replace(model.faces[deck], holes=(hole,)))
    web = _plate(model, (2, -1, -1), (2, 6, -1), (2, 6, 1), (2, -1, 1))
    _plate(model, (-1, 3, -1), (7, 3, -1), (7, 3, 1), (-1, 3, 1))
    _plate(model, (20, 0, 0), (22, 0, 0), (22, 2, 0), (20, 2, 0))
    _beam(model, (0, 1, 0), (4, 1, 0), (7, 4, 0))
    _beam(model, (1, 0, 0), (1, 5, 0))
    beam = _beam(model, (3, 4, -1), (3, 4, 1))
    _beam(model, (0, 4, 0), (5, 4, 0))
    _beam(model, (21, -1, 0), (21, 3, 0))
    return model, dict(deck=deck, web=web, beam=beam)


def _heave_plate():
    """A plate with a circle of beams and free radial webs: the two seam policies cut it differently."""
    model = GeometryModel()
    _plate(model, (-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0))
    angles = np.arange(25)*np.pi/12
    ring = model.add_points([(6*np.cos(a), 6*np.sin(a), 0) for a in angles[:-1]])
    ring.append(ring[0])
    for start in range(0, 24, 2):
        model.add_member((model.add_arc(*ring[start:start+3]),))
        inner = model.add_point(5*np.cos(angles[start]), 5*np.sin(angles[start]), 0)
        model.add_member((model.add_line(inner, ring[start]),))
    return model


def _outcome(model, *, store=None, policy="connect", operands=None):
    """Everything a caller sees of the plan, or of the refusal."""
    options = {} if store is None else {"reuse": store}
    try:
        plan = plan_intersections(model, _operands(model) if operands is None else operands, policy=policy, **options)
    except GeometryError as error:
        return type(error), str(error)
    try:
        return encode_intersection_plan(plan, job_id="job")
    except PlanAdoptionRefused:                  # curved supports outside the transport's records
        return plan.content_checksum, exact_projection(plan)


def _same(model, store, **options):
    fresh = _outcome(model, **options)
    assert _outcome(model, store=store, **options) == fresh
    return fresh


def _counts(store):
    return {kind: (getattr(store.report, kind).reused, getattr(store.report, kind).calculated) for kind in reuse.KINDS}


def _move(model, vertices, delta):
    for vertex in sorted(set(vertices)):
        model.move_point(vertex, *(np.asarray(model.vertex_position(vertex)) + delta))


def _face_vertices(model, face):
    return [model.oriented_start_vertex(use) for use in model.faces[face].loop]


def _member_vertices(model, member):
    edges = [model.edges[model.member_edge_uses[use].edge_id] for use in model.members[member].edge_use_ids]
    return [vertex for edge in edges for vertex in (edge.start, edge.end)]


# ---------------------------------------------------------------------------------------------- same plan, local work

def test_an_unchanged_model_calculates_only_what_is_never_stored():
    model, _ = _panel()
    store = IntersectionReuse()
    first = _same(model, store)
    assert type(first) is bytes and store.report.declined is None
    before = _counts(store)
    assert all(reused == 0 and calculated for reused, calculated in before.values())
    _same(model, store)
    after = _counts(store)
    assert {kind: calculated for kind, (_, calculated) in after.items()} == dict.fromkeys(reuse.KINDS, 0)
    assert {kind: sum(value) for kind, value in after.items()} == {kind: sum(value) for kind, value in before.items()}
    assert len(store) == sum(calculated for _, calculated in before.values())


def test_local_edits_calculate_only_the_steps_they_touch():
    model, parts = _panel()
    store = IntersectionReuse()
    _same(model, store)
    total = _counts(store)["arrangement"][1]
    far = _plate(model, (30, 0, 0), (31, 0, 0), (31, 1, 0), (30, 1, 0))
    _same(model, store)
    assert all(calculated == 0 for _, calculated in _counts(store).values())
    crossing = _plate(model, (20.5, .5, -1), (21.5, .5, -1), (21.5, .5, 1), (20.5, .5, 1))
    _same(model, store)
    assert _counts(store)["arrangement"] == (total-1, 2)            # the crossed plate and the new one
    assert _counts(store)["face_pair"][1] == 1
    _move(model, _face_vertices(model, crossing), (0, .25, 0))
    _same(model, store)
    assert _counts(store)["arrangement"] == (total-1, 2)
    model.remove_face(crossing)
    _same(model, store)
    assert all(calculated == 0 for _, calculated in _counts(store).values())      # the earlier state is still known
    model.remove_face(far)
    _same(model, store)
    assert all(calculated == 0 for _, calculated in _counts(store).values())
    _move(model, _member_vertices(model, parts["beam"]), (.5, 0, 0))
    _same(model, store)
    reused, calculated = _counts(store)["arrangement"]
    assert calculated and reused
    assert 0 < _counts(store)["axis_axis"][1] < _counts(store)["axis_axis"][0]


def _edits(model, parts, rng):
    """One random edit of the panel."""
    kind = rng.integers(7)
    x, y = rng.integers(0, 14, 2)/2
    lean = int(rng.integers(0, 2))
    if kind == 0:
        parts.setdefault("plates", []).append(_plate(
            model, (x, y, -1), (x+1.5, y, -1), (x+1.5, y+lean, 1), (x, y+lean, 1)))
    elif kind == 1:
        parts.setdefault("beams", []).append(_beam(model, (x, y, 0), (x+rng.integers(1, 4), y+rng.integers(0, 3), 0)))
    elif kind == 2:
        _move(model, _face_vertices(model, parts["web"]), (rng.choice([-.5, .5, 1e-10]), 0, 0))
    elif kind == 3:
        _move(model, _member_vertices(model, parts["beam"]), (0, rng.choice([-.5, .5]), 0))
    elif kind == 4 and parts.get("plates"):
        model.remove_face(parts["plates"].pop(rng.integers(len(parts["plates"]))))
    elif kind == 5 and parts.get("beams"):
        model.remove_member(parts["beams"].pop(0))
    elif kind == 6:
        model.set_document_settings(tolerance=TolerancePolicy(length=float(rng.choice([1e-9, 1e-8]))))


@pytest.mark.parametrize("seed", range(6))
def test_random_edit_sequences(seed):
    rng = np.random.default_rng(seed)
    model, parts = _panel()
    store = IntersectionReuse()
    plans = reused = 0
    for step in range(12):
        plans += type(_same(model, store)) is bytes
        assert store.report.declined is None
        reused += sum(value[0] for value in _counts(store).values())
        if step == 6:
            store = IntersectionReuse.from_bytes(store.to_bytes())
        _edits(model, parts, rng)
    assert plans > 3 and reused > 50


def test_tolerance_and_seam_policy():
    model, _ = _panel()
    store = IntersectionReuse()
    first = _same(model, store)
    ring = IntersectionBatchPolicy(seam_policy="ring_split")
    second = _same(model, store, policy=ring)
    assert _counts(store)["arrangement"][0] == 0 and _counts(store)["face_pair"][1] == 0
    model.set_document_settings(tolerance=TolerancePolicy(length=1e-7))
    third = _same(model, store)
    assert all(reused == 0 for reused, _ in _counts(store).values())
    model.set_document_settings(tolerance=TolerancePolicy())
    _same(model, store, policy=ring)
    assert all(calculated == 0 for _, calculated in _counts(store).values())
    assert len({first, second, third}) == 3


def test_the_seam_policy_of_the_environment(monkeypatch):
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    monkeypatch.setenv("ANYGEOMETRY_SEAM_POLICY", "ring_split")
    _same(model, store)
    assert _counts(store)["arrangement"][0] == 0


def _tube(shape):
    model = shape()
    _plate(model, (-3, -3, 1.5), (3, -3, 1.5), (3, 3, 1.5), (-3, 3, 1.5))
    _plate(model, (-3, -3, 9), (3, -3, 9), (3, 3, 9), (-3, 3, 9))
    _beam(model, (-3, .2, 1), (3, .2, 1))
    _beam(model, (0, -3, 1.5), (0, 3, 1.5))
    _beam(model, (0, 0, 8), (0, 0, 10))
    return model


def test_curved_plates():
    model = _tube(lambda: cone(1., 1.5, 3., circumferential_segments=4))
    store = IntersectionReuse()
    _same(model, store)
    _plate(model, (1, -4, 8.5), (1, 4, 8.5), (1, 4, 9.5), (1, -4, 9.5))
    _same(model, store)
    assert _counts(store)["arrangement"][1] >= 6                    # four curved faces are never stored
    before = _counts(store)["axis_axis"]
    assert before[0] and not before[1]
    _same(model, store)
    reused, calculated = _counts(store)["arrangement"]
    assert reused >= 2 and calculated >= 4


def test_arcs_in_plates_and_beams_are_reused():
    model = GeometryModel()
    a, via, b = model.add_points(((0, 0, 0), (2, 2, 0), (4, 0, 0)))
    arc = model.add_arc(a, via, b)
    c = model.add_point(2, -.5, 0)
    model.add_face([arc, model.add_line(b, c), model.add_line(c, a)], surface=Plane((0, 0, 0), (4, 0, 0), (0, 4, 0)))
    model.add_member((model.add_arc(*model.add_points(((1, -1, 0), (2, 1.5, 0), (3, -1, 0)))),))
    _plate(model, (-1, .5, -1), (5, .5, -1), (5, .5, 1), (-1, .5, 1))
    store = IntersectionReuse()
    assert type(_same(model, store)) is bytes
    _same(model, store)
    assert all(calculated == 0 for _, calculated in _counts(store).values())


def _curve_kinds(plan):
    return {type(path.curve).__name__ for arrangement in plan.arrangements for path in arrangement.paths}


def _pipe_and_plates():
    """A pipe of four patches; two plates nearly along it, whose cuts are Bezier-quadric charts; one across it."""
    model = cylinder(1., 6., circumferential_segments=4)
    plates = [_plate(model, (-3, y, -4.5), (3, y, -4.5), (3, y + lean, 13), (-3, y + lean, 13))
              for y, lean in ((.2, 1e-5), (.35, 1e-9))]
    plates.append(_plate(model, (-3, -3, 2), (3, -3, 2), (3, 3, 2), (-3, 3, 2)))
    loose = _plate(model, (5, 5, 0), (6, 5, 0), (6, 6, 0), (5, 6, 0))
    return model, plates, loose


def test_plates_cut_by_a_pipe_are_reused():
    model, plates, loose = _pipe_and_plates()
    store = IntersectionReuse()
    _same(model, store)
    _move(model, _face_vertices(model, loose), (0., 0., .1))
    plan = plan_intersections(model, _operands(model), policy="connect", reuse=store)
    assert store.report.arrangement.reused >= len(plates)
    assert {"BezierQuadricCurve", "EllipticArc"} <= _curve_kinds(plan)
    _same(model, store)


def _pipe_and_wall():
    """A pipe of four patches with a plate across it, and a wall that meets another plate but not the pipe."""
    model = cylinder(1., 6., circumferential_segments=4)
    _plate(model, (-3, -3, 2), (3, -3, 2), (3, 3, 2), (-3, 3, 2))
    _plate(model, (4, 4, 0), (6, 4, 0), (6, 6, 0), (4, 6, 0))
    wall = _plate(model, (5, 3, -1), (5, 7, -1), (5, 7, 1), (5, 3, 1))
    return model, wall


def test_pairs_with_a_pipe_are_reused_after_an_edit_elsewhere():
    model, wall = _pipe_and_wall()
    store = IntersectionReuse()
    _same(model, store)
    _same(model, store)
    unchanged = _counts(store)
    # What is left are patches next to each other: their pairs read the sheets of the model.
    assert unchanged["face_pair"][0] >= 5 and unchanged["arrangement"] == (7, 0)
    _move(model, _face_vertices(model, wall), (.25, 0., 0.))
    _same(model, store)
    reused, calculated = _counts(store)["face_pair"]
    assert calculated == unchanged["face_pair"][1] + 1 and reused == unchanged["face_pair"][0] - 1
    assert _counts(store)["arrangement"] == (5, 2)


def test_crossing_pipes_are_reused():
    model = cylinder(1., 6., circumferential_segments=4)
    model.insert_model(cylinder(.4, 6., origin=(-3, 0, 3.1), axis=(1, 0, 0), radial_direction=(0, 1, 0),
                                circumferential_segments=3))
    loose = _plate(model, (5, 5, 0), (6, 5, 0), (6, 6, 0), (5, 6, 0))
    store = IntersectionReuse()
    _same(model, store)
    _move(model, _face_vertices(model, loose), (0., 0., .1))
    plan = plan_intersections(model, _operands(model), policy="connect", reuse=store)
    assert "CylinderIntersectionCurve" in _curve_kinds(plan)
    assert store.report.face_pair.reused >= 10 and store.report.arrangement.calculated == 0
    _same(model, store)


def test_the_sharing_that_can_differ_changes_no_value_and_no_applied_model(monkeypatch):
    """The documented case: plates beside a pipe that do not cut it, between two of its patches, and a full cache."""
    from anygeometry import apply_intersections, branch_algebra
    calculate = branch_algebra._cached_poly_plan.__wrapped__

    def plan_and_apply(size, store):
        model = cylinder(1., 6., circumferential_segments=4)
        _plate(model, (-3, .2, -4.5), (3, .2, -4.5), (3, .2 + 1e-5, 13), (-3, .2 + 1e-5, 13))
        for y in (.3, .35):
            _plate(model, (-.3, y, 1), (.3, y, 1), (.3, y + 3e-6, 4), (-.3, y + 3e-6, 4))
        model._model_id = UUID("12345678-1234-5678-1234-567812345678")
        monkeypatch.setattr(branch_algebra, "_cached_poly_plan", lru_cache(maxsize=size)(calculate))
        plan = plan_intersections(model, _operands(model), policy="connect", reuse=store)
        packet = encode_intersection_plan(plan, job_id="reuse")
        apply_intersections(model, plan, policy="connect")
        return packet, exact_projection(plan), json.dumps(to_dict(model), sort_keys=True)
    store = IntersectionReuse()
    plan_and_apply(512, store)
    full, reused = plan_and_apply(2, None), plan_and_apply(2, store)
    assert store.report.face_pair.reused
    assert full[0] != reused[0]                 # should this ever be equal, the documented limit is gone
    assert full[1:] == reused[1:]
    assert plan_and_apply(512, None) == plan_and_apply(512, store)


def test_the_support_that_pairs_share_through_the_plan_cache(monkeypatch):
    """The cuts of one plate with the patches of a pipe hold one quadric object, and the bytes of a plan show it."""
    from anygeometry import branch_algebra
    model, _, _ = _pipe_and_plates()
    store = IntersectionReuse()
    expected = _same(model, store)
    branch_algebra._cached_poly_plan.cache_clear()
    assert _outcome(model, store=store) == expected
    curves = {id(path.curve): path.curve for arrangement in plan_intersections(
        model, _operands(model), policy="connect", reuse=store).arrangements for path in arrangement.paths
        if type(path.curve).__name__ == "BezierQuadricCurve"}.values()
    assert len({id(curve.second) for curve in curves}) < len({id(curve.first) for curve in curves})
    lengths = {len(expected)}
    for size in (1, 2):                          # a full cache: a reused cut enters it as a calculated one does
        with monkeypatch.context() as patch:
            patch.setattr(branch_algebra, "_cached_poly_plan", lru_cache(maxsize=size)(
                branch_algebra._cached_poly_plan.__wrapped__))
            filled = IntersectionReuse()
            lengths.add(len(_same(model, filled)))
            _same(model, filled)
    assert len(lengths) > 1                      # the bytes do show the sharing
    kept = {key: entry for key, entry in store._entries.items() if entry[0] == "face_pair"}
    monkeypatch.setattr(reuse, "_planned", lambda first, second: replace(second))
    store._entries.clear()
    store._entries.update(kept)                  # so that the traces come from the store and the arrangements do not
    monkeypatch.setattr(reuse, "_unpack", lambda packet, inputs=reuse._NOTHING: reuse._rebuild(
        json.loads(packet), inputs.objects, [], reuse._result_types()))
    assert _outcome(model, store=store) != expected


_PIPES = (("across", (-2.5, 0., 3.1), (1., 0., 0.), (0., 1., 0.)), ("aside", (-2.5, .4, 2.2), (1., 0., 0.), (0., 1., 0.)),
          ("into", (0., 0., 3.), (0., 1., 0.), (1., 0., 0.)), ("brace", (0., .1, 1.5), (.8, 0., .6), (0., 1., 0.)))


def _pipe_plate(rng):
    kind, z, y = rng.integers(5), rng.integers(1, 11)/2, rng.integers(-5, 6)/5
    lean = float(rng.choice([1e-5, 1e-7, 1e-9]))
    return [((-3, -3, z), (3, -3, z), (3, 3, z), (-3, 3, z)),                          # through the pipe
            ((0, -.7, z), (3, -.7, z), (3, .7, z), (0, .7, z)),                        # into it
            ((-3, -3, z-y), (3, -3, z-y), (3, 3, z+y), (-3, 3, z+y)),                  # inclined
            ((-3, y, -4.5), (3, y, -4.5), (3, y+lean, 13), (-3, y+lean, 13)),          # nearly along it
            ((5, y, z), (6, y, z), (6, y+1, z), (5, y+1, z))][kind]                    # clear of it


@pytest.mark.parametrize("seed", range(6))
def test_random_edits_of_models_with_pipes(seed):
    """Pipes through and into plates, crossing pipes, a pipe that lost a patch, and the model after its plan was
    applied (patches with holes and with cut boundaries)."""
    rng = np.random.default_rng(seed)
    parts = [_pipe_plate(rng), _pipe_plate(rng), ((-3, .2, 1), (3, .2, 1))]
    other, segments, lost, applied = int(rng.integers(5)), 3 + seed % 2, seed % 3 == 0, seed % 2 == 0
    store = IntersectionReuse()
    plans = reused = 0
    for step in range(4):
        model = cylinder(1., 6., circumferential_segments=segments)
        if lost:
            model.remove_sheet(1)
            model.remove_face(min(model.faces))
        if other < 4:
            _, origin, axis, radial = _PIPES[other]
            model.insert_model(cylinder(.4, 5., origin=origin, axis=axis, radial_direction=radial,
                                        circumferential_segments=3))
        for points in parts:
            (_plate if len(points) == 4 else _beam)(model, *points)
        plan = _same(model, store)
        reused += store.report.face_pair.reused + store.report.arrangement.reused
        if step == 1:
            store = IntersectionReuse.from_bytes(store.to_bytes())
        if applied and step == 2 and type(plan) is bytes:
            try:
                apply_intersections(model, plan_intersections(model, _operands(model), policy="connect"),
                                    policy="connect")
            except anygeometry.GeometryError:
                pass
            else:
                for height in (.7, .9):
                    _plate(model, (-3, -3, height), (3, -3, height), (3, 3, height), (-3, 3, height))
                    _same(model, store)
        plans += type(plan) is bytes
        parts[int(rng.integers(2))] = _pipe_plate(rng)
    assert reused > 5


def _partial_domains():
    """Domains of partial cylinders with every ordinary kind of certificate."""
    model = cylinder(1., 6., circumferential_segments=4)
    found = {}
    for step in range(2):
        for face in model.faces:
            domain = model._material_domain(face)
            if domain._default_partial_trim is not None:
                found.setdefault(type(domain._default_partial_trim[0]).__name__, (model, domain))
        if step == 0:
            _plate(model, (-3, -3, 2), (3, -3, 2), (3, 3, 2.5), (-3, 3, 2.5))
            apply_intersections(model, plan_intersections(model, _operands(model), policy="connect"), policy="connect")
    return found


def test_every_slot_of_a_partial_cylinder_is_in_its_key():
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.surfaces import Cylinder
    found = _partial_domains()
    assert len(found) >= 2

    def digest(domain, **changes):
        copy = object.__new__(type(domain))
        for item in fields(domain):
            object.__setattr__(copy, item.name, changes.get(item.name, getattr(domain, item.name)))
        return reuse._digest(reuse._domain_content(copy))[0]
    for model, domain in found.values():
        certificate, boundaries = domain._default_partial_trim
        (alias, authored), *others = domain._reversals
        assert type(alias) is EllipticArc and type(domain.support) is Cylinder
        changes = [
            {}, {"face_id": domain.face_id + 1}, {"support": replace(domain.support)},
            {"boundaries": (boundaries[0][1:] + boundaries[0][:1], *boundaries[1:])},
            {"_default_partial_trim": None}, {"_default_partial_trim": (None, boundaries)},
            # an equal loop that is another object: the certificate no longer binds the boundary
            {"_default_partial_trim": (certificate, tuple([tuple([*loop]) for loop in map(list, boundaries)]))},
            {"_reversals": None}, {"_reversals": ((alias, replace(authored)), *others)},
            # an equal curve that is not the one in the boundary
            {"_reversals": ((replace(alias), authored), *others)},
            {"_reversals": ((alias, alias), *others)}]
        assert len({digest(domain, **change) for change in changes}) == len(changes)
        for slot in reuse._DOMAIN_EMPTY:
            with pytest.raises(reuse._Unaudited):
                digest(domain, **{slot: ()})


def test_certificates_are_encoded_field_by_field():
    """Every field of a certificate that is not a cache changes the key; a cache does not."""
    for name, (_, domain) in _partial_domains().items():
        certificate = domain._default_partial_trim[0]
        before = reuse._digest(certificate)[0]
        for item in fields(certificate):
            kept = getattr(certificate, item.name)
            object.__setattr__(certificate, item.name, "another value")
            assert reuse._digest(certificate)[0] != before, (name, item.name)
            object.__setattr__(certificate, item.name, kept)
        chart = getattr(certificate, "chart", None)
        if chart is not None:
            chart._reversals[1] = 2
            with pytest.raises(reuse._Unaudited):
                reuse._digest(certificate)
            chart._reversals.clear()
            chart._binds["key"] = object()
            assert reuse._digest(certificate)[0] == before
            del chart._binds["key"]


def test_the_objects_two_faces_share_are_in_the_key_of_their_pair():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
    support, corners = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0., 0., 0.), (1., 0., 0.), (1., 1., 0.))
    lines = [LinePath(corners[i], corners[(i+1) % 3]) for i in range(3)]
    one = MaterialDomain(1, support, (tuple(map(ArrangementPath, lines)),))
    keys = set()
    for curves in (lines, [lines[0], *map(replace, lines[1:])], list(map(replace, lines))):
        store = IntersectionReuse()
        session = reuse._Session(store, TolerancePolicy())
        other = MaterialDomain(2, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), (tuple(map(ArrangementPath, curves)),))
        session.face_pair(one, other, None, 1e-9, (1e-9, 1e-9), lambda: None, lambda model, points: ())
        keys.update(store._entries)
    assert len(keys) == 3


def test_the_declarations_of_all_audited_types_are_the_reviewed_ones():
    """A field added to one of them leaves the type out: its steps are calculated until the field is reviewed."""
    assert len(reuse._record_types()) == 24
    assert all(reuse._record_types.__wrapped__()[cls] == record for cls, record in reuse._record_types().items())


def test_a_new_field_of_an_audited_type_is_not_audited(monkeypatch):
    from anygeometry import intersection_reuse
    real = intersection_reuse.fields
    monkeypatch.setattr(reuse, "fields", lambda cls: (*real(cls), *real(IntersectionBatchPolicy)[:1]))
    assert reuse._record_types.__wrapped__() == {}


def test_a_plate_that_touches_at_a_point():
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    _plate(model, (21, 1.5, 0), (21.5, 1.5, 1), (21, 1.5, 2), (20.5, 1.5, 1))
    _same(model, store)
    _same(model, store)
    assert all(calculated == 0 for _, calculated in _counts(store).values())


def test_a_refusal_is_the_same_and_is_not_stored():
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    stored = len(store)
    overlap = _plate(model, (21, 1, 0), (23, 1, 0), (23, 3, 0), (21, 3, 0))
    for _ in range(3):
        kind, message = _same(model, store)
        assert issubclass(kind, GeometryError) and "overlap" in message
        assert len(store) == stored
        assert store.report.face_pair.calculated == 1
    model.remove_face(overlap)
    assert type(_same(model, store)) is bytes


def test_coplanar_neighbours_depend_on_the_model_and_are_not_stored():
    """Whether two coplanar faces share a sheet is model content outside the pair key."""
    model = GeometryModel()
    points = model.add_points(((0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0), (0, 1, 0)))
    shared = model.add_line(points[1], points[4])
    first, second = (model.add_face([model.add_line(a, b) for a, b in zip(loop, loop[1:])] + [shared]) for loop in (
        [points[4], points[5], points[0], points[1]], [points[1], points[2], points[3], points[4]]))
    store = IntersectionReuse()
    for _ in range(2):
        _same(model, store)
        assert store.report.face_pair == reuse.ReuseCount(0, 1, 0)
    model.add_sheet((first, second))
    _same(model, store)
    assert store.report.face_pair.reused == 0


# ---------------------------------------------------------------------------------------------- the key is complete

def _changed_model(kind):
    """An edit after which steps of ``kind`` must be calculated again."""
    model, parts = (_heave_plate(), {}) if kind == "seam" else _panel()

    def edit():
        if kind == "beam":
            _move(model, _member_vertices(model, parts["beam"]), (.5, 0, 0))
            _move(model, [min(model.vertices, key=lambda v: abs(np.asarray(model.vertex_position(v))
                                                              - (7, 4, 0)).sum())], (0, .25, 0))
        elif kind == "plate":
            _move(model, _face_vertices(model, parts["web"]), (.25, 0, 0))
        elif kind == "tolerance":
            model.set_document_settings(tolerance=TolerancePolicy(length=1e-7))
    return model, edit


@pytest.mark.parametrize("step, dropped, change", [
    ("face_pair", ("first",), "plate"), ("face_pair", ("second",), "plate"),
    ("axis_face", ("curve",), "beam"), ("axis_face", ("domain",), "plate"),
    ("axis_axis", ("first",), "beam"), ("axis_axis", ("second",), "beam"),
    ("arrangement", ("inputs",), "plate"), ("arrangement", ("seam_policy",), "seam"),
    ("arrangement", ("tolerance", "area_tolerance", "environment"), "tolerance"),
    ("axis_axis", ("tolerance", "environment"), "tolerance")])
def test_a_key_without_one_of_its_parts_gives_a_wrong_plan(monkeypatch, step, dropped, change):
    """The comparison of these tests finds a wrong key; with the real key the same edit is right."""
    ring = IntersectionBatchPolicy(seam_policy="ring_split")

    def run():
        model, edit = _changed_model(change)
        store = IntersectionReuse()
        policy = ring if change == "seam" else "connect"
        try:
            if _outcome(model, store=store) != _outcome(model):
                return False                     # two steps of one plan had the same key
            edit()
            return _outcome(model, store=store, policy=policy) == _outcome(model, policy=policy)
        except Exception:                        # a mismatched arrangement may also break a later step
            return False
    assert run()
    real = reuse._Session._key

    def short(self, kind, **parts):
        if kind != step:
            return real(self, kind, **parts)
        kept, self.environment = self.environment, b"" if "environment" in dropped else self.environment
        try:
            return real(self, kind, **{name: part for name, part in parts.items() if name not in dropped})
        finally:
            self.environment = kept
    monkeypatch.setattr(reuse._Session, "_key", short)
    if (step, change) == ("axis_axis", "tolerance"):
        # Junction parameters of clear crossings do not depend on the tolerance: only the key can show it here.
        model, edit = _changed_model(change)
        store = IntersectionReuse()
        _outcome(model, store=store)
        edit()
        _outcome(model, store=store)
        assert store.report.axis_axis.reused
    else:
        assert not run()


def test_float_types_signs_and_shared_objects_are_part_of_the_key():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
    session = reuse._Session(IntersectionReuse(), TolerancePolicy())
    values = [LinePath((0., 0., 0.), (1., 0., 0.)), LinePath((-0., 0., 0.), (1., 0., 0.)),
              LinePath((np.float64(0.), 0., 0.), (1., 0., 0.)), LinePath((1., 0., 0.), (0., 0., 0.))]
    assert len({session._curve(value) for value in values}) == 4
    assert session._curve(LinePath([0., 0., 0.], (1., 0., 0.))) != session._curve(values[0])
    assert session._curve(LinePath((0., 0., float("nan")), (1., 0., 0.))) is None
    assert session._curve(LinePath((0, 0., 0.), (1., 0., 0.))) is None                 # an int coordinate
    assert len({reuse._number(value) for value in (1., np.float64(1.), 0., -0.)}) == 4
    model = GeometryModel()
    domain = MaterialDomain.from_model(model, _plate(model, (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)))
    line = LinePath((.5, -1., 0.), (.5, 2., 0.))
    one = ArrangementPath(line, owners=(1, 2))
    twin = ArrangementPath(LinePath(line.start, line.end), owners=(1, 2))
    shared = [reuse._digest((reuse._domain_content(domain), traces, ()))[0] for traces in ((one, one), (one, twin))]
    assert shared[0] != shared[1]


def test_a_stored_value_cannot_be_changed_through_a_plan():
    model, _ = _panel()
    store = IntersectionReuse()
    first = plan_intersections(model, _operands(model), policy="connect", reuse=store)
    second = plan_intersections(model, _operands(model), policy="connect", reuse=store)
    expected = _outcome(model)
    for plan in (first, second):
        for arrangement in plan.arrangements:
            for path in arrangement.paths:
                object.__setattr__(path.curve, "start" if hasattr(path.curve, "start") else "center", (9., 9., 9.))
            object.__setattr__(arrangement, "area", -1.)
    assert all(type(packet) is bytes for _, packet in store._entries.values())
    assert _outcome(model, store=store) == expected


def test_a_reused_arrangement_holds_the_live_support():
    model, _ = _panel()
    store = IntersectionReuse()
    for _ in range(2):
        plan = plan_intersections(model, _operands(model), policy="connect", reuse=store)
        plain = plan_intersections(model, _operands(model), policy="connect")
        same = [a.support is model.faces[a.face_id].surface for a in plan.arrangements]
        assert same == [a.support is model.faces[a.face_id].surface for a in plain.arrangements]
    assert store.report.arrangement.reused


# ---------------------------------------------------------------------------------------------- hidden inputs

def test_every_context_variable_of_the_package_declines():
    _opt_ins()                                   # loads the modules
    assert reuse._active_context() is None
    from anygeometry.analytic_roots import _ROOT_MEMO
    from anygeometry.runtime_diagnostics import _COLLECTORS, _RECORD_COLLECTORS
    observing = {id(variable) for variable in (_ROOT_MEMO, _COLLECTORS, _RECORD_COLLECTORS)}
    variables = [variable for variable in reuse._context_variables() if id(variable) not in observing]
    names = {variable.name for variable in variables}
    assert {"r3_source_station_identity", "r4_experimental_angular_patch", "r4_experimental_trim_coverage",
            "junction_bounds", "junction_sweep_rejection", "anygeometry_exact_predicates_trace",
            "anygeometry_sector_endpoint_incidence"} <= names
    for variable in variables:
        token = variable.set(object())
        try:
            assert reuse._active_context() == variable.name
        finally:
            variable.reset(token)
        for default in (True, False, None, ()):                    # an explicit default is not a change
            if contextvars.Context().run(variable.get) is default:
                token = variable.set(default)
                assert reuse._active_context() is None
                variable.reset(token)


def _opt_ins():
    from anygeometry.arrangement_geometry import _junction_bounds_policy
    from anygeometry.r3_source_stations import experimental_source_station_identity
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
    from anygeometry.r4_trim_membership import experimental_trim_membership
    return {"r3": experimental_source_station_identity, "patch": experimental_angular_patch,
            "sector": experimental_sector_endpoint_incidence, "trim": experimental_trim_membership,
            "bounds": lambda: _junction_bounds_policy(True)}


@pytest.mark.parametrize("name", ["r3", "patch", "sector", "trim", "bounds"])
def test_opt_ins_calculate_everything_and_leave_the_store_alone(name):
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    entries = dict(store._entries)
    with _opt_ins()[name]():
        _same(model, store)
        assert store.report.declined.startswith("the context variable")
    assert store._entries == entries
    _same(model, store)
    assert store.report.declined is None


def test_the_module_switch_and_the_numpy_error_state_are_in_the_key(monkeypatch):
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    monkeypatch.setattr(material_arrangement, "_SEAM_RETRY_ENABLED", False)
    _same(model, store)
    assert all(reused == 0 for reused, _ in _counts(store).values())
    monkeypatch.undo()
    with np.errstate(divide="ignore"):
        _same(model, store)
        assert all(reused == 0 for reused, _ in _counts(store).values())
    with np.errstate(over="call"):
        _same(model, store)
        assert "NumPy" in store.report.declined
    _same(model, store)
    assert all(calculated == 0 for _, calculated in _counts(store).values())


def test_no_module_switch_or_environment_read_was_added_without_review():
    """A new switch must enter ``_switches`` (or be shown to be unread by the four steps) before this list grows."""
    switches, reads = set(), set()
    for path in sorted(SRC.rglob("*.py")):
        name = path.relative_to(SRC).as_posix()
        if name.startswith("_planning_"):        # the thread and process routes, which do not use a store
            continue
        text = path.read_text(encoding="utf-8")
        for node in ast.parse(text).body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
                node, ast.AnnAssign) else []
            if targets and isinstance(node.value, ast.Constant) and type(node.value.value) is bool:
                switches.update((name, target.id) for target in targets if isinstance(target, ast.Name))
        switches.update((name, item) for line in re.findall(r"^\s+global (.+)$", text, re.M)
                        if re.fullmatch(r"[\w, ]+", line) for item in line.split(", "))
        if re.search(r"os\.environ|getenv", text):
            reads.add(name)
    assert switches == {
        ("material_arrangement.py", "_SEAM_RETRY_ENABLED"),                                   # in every key
        ("nurbs_surface_intersection/_bernstein.py", "ZERO_TOLERANT_DEGENERATE"),             # NURBS: never stored
        ("_canonical_curve_runtime.py", "_CONTEXT")}                                          # NURBS: never stored
    assert reads == {"audit_parallel.py",               # not planning
                     "backend.py",                      # read once at import; in the fingerprint
                     "batch_intersections.py",          # resolved before the steps (mode, seams, routes)
                     "intersection_reuse.py"}           # the fingerprint


def test_a_new_slot_of_the_material_domain_declines(monkeypatch):
    model, _ = _panel()
    monkeypatch.setattr(reuse, "_DOMAIN_CACHES", reuse._DOMAIN_CACHES[1:])
    store = IntersectionReuse()
    _same(model, store)
    assert "material domain" in store.report.declined and len(store) == 0


@pytest.mark.parametrize("slot", reuse._DOMAIN_EMPTY)
def test_a_filled_hidden_domain_slot_is_not_audited(slot):
    model = GeometryModel()
    domain = material_arrangement.MaterialDomain.from_model(
        model, _plate(model, (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)))
    reuse._domain_content(domain)
    object.__setattr__(domain, slot, ())
    with pytest.raises(reuse._Unaudited):
        reuse._domain_content(domain)


def test_unaudited_paths_and_curves_are_calculated():
    from anygeometry.arrangement_geometry import BezierPath, LinePath
    from anygeometry.material_arrangement import ArrangementPath, SourceStationPath
    line = LinePath((0., 0., 0.), (1., 0., 0.))
    reuse._digest(ArrangementPath(line))
    for path in (ArrangementPath(line, event=object()),
                 SourceStationPath(line, identity_curve=line, endpoint_stations=()),
                 ArrangementPath(BezierPath((line.start, line.end)))):
        with pytest.raises(reuse._Unaudited):
            reuse._digest(path)


def test_curve_provenance_is_in_the_key():
    from anygeometry.exact_curves import EllipticArc
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 1.)
    backward = arc.subcurve(1., 0.)
    bare = replace(backward, reversal_of=None)
    assert backward.reversal_of is not None
    session = reuse._Session(IntersectionReuse(), TolerancePolicy())
    assert session._curve(backward) != session._curve(bare)


def test_the_pair_step_reads_nothing_of_the_model_but_its_tolerance():
    view = reuse._ToleranceOnly(GeometryModel())
    assert view.tolerance == TolerancePolicy() and not view.touched
    for read in (lambda: view.faces, lambda: getattr(view, "x", None), lambda: hasattr(view, "sheets")):
        view.touched = False
        with pytest.raises(reuse._OutsideKey):
            read()
        assert view.touched


@pytest.mark.parametrize("category", [Warning, RuntimeWarning, DeprecationWarning, np.exceptions.ComplexWarning])
def test_warning_filters_that_raise_decline(category):
    model, _ = _panel()
    store = IntersectionReuse()
    with warnings.catch_warnings():
        warnings.simplefilter("error", category)
        _same(model, store)
    assert "warning" in store.report.declined and len(store) == 0


def test_a_raising_filter_for_a_foreign_category_does_not_decline():
    foreign = type("Foreign", (UserWarning,), {"__module__": "pytest"})
    with warnings.catch_warnings():
        warnings.simplefilter("error", foreign)
        assert not reuse._warnings_raise()


# ---------------------------------------------------------------------------------------------- budgets, routes, polls

@pytest.mark.parametrize("limits", [{"max_predicates": 40}, {"max_predicates": 10**6}, {"max_candidate_pairs": 3},
                                    {"max_candidate_pairs": 10**6}])
def test_a_budget_calculates_everything(limits):
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    entries = dict(store._entries)
    _same(model, store, policy=IntersectionBatchPolicy(**limits))
    assert "budget" in store.report.declined and store._entries == entries


def test_other_routes_leave_the_store_alone(monkeypatch):
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    entries = dict(store._entries)
    _same(model, store, policy=IntersectionBatchPolicy(planning_mode="topology_certified"))
    assert "topology-certified" in store.report.declined
    monkeypatch.setenv("ANYGEOMETRY_PLANNING_THREADS", "2")
    _same(model, store)
    assert "parallel" in store.report.declined
    monkeypatch.undo()
    assert store._entries == entries


def test_an_epoch_declines():
    assert reuse._ineligible(GeometryModel(), IntersectionBatchPolicy(), "exact", ()) == "planning in a preparation epoch"


def test_the_model_after_its_plan_was_applied():
    model, _ = _panel()
    store = IntersectionReuse()
    plan = plan_intersections(model, _operands(model), policy="connect", reuse=store)
    anygeometry.apply_intersections(model, plan, policy="connect")
    _same(model, store)


@pytest.mark.parametrize("bad", [{}, 1, "store", object()])
def test_another_object_is_refused(bad):
    with pytest.raises(GeometryError, match="IntersectionReuse"):
        plan_intersections(GeometryModel(), (), policy="connect", reuse=bad)


def test_a_callback_that_changes_the_numpy_error_state_ends_reuse(monkeypatch):
    """NumPy before 2 keeps that state in the thread, where comparing contexts does not see the change."""
    monkeypatch.setattr(reuse.contextvars, "copy_context", dict)
    model, _ = _panel()
    store = IntersectionReuse()

    def check():
        np.seterr(divide="raise")
        return False
    with np.errstate(divide="ignore"):
        plan_intersections(model, _operands(model), policy=IntersectionBatchPolicy(cancellation_check=check), reuse=store)
    assert "callback" in store.report.declined and len(store) == 0


def test_a_tolerance_that_is_no_finite_number_is_left_to_the_planner():
    model, _ = _panel()
    tolerance = TolerancePolicy()
    object.__setattr__(tolerance, "length", float("nan"))
    assert reuse._ineligible(model, IntersectionBatchPolicy(), "exact", None) is None
    model._tolerance = tolerance
    assert "tolerance" in reuse._ineligible(model, IntersectionBatchPolicy(), "exact", None)


def test_cancellation_is_polled_with_a_full_store():
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    entries, polls = dict(store._entries), [0]

    def count():
        polls[0] += 1
        return False
    expected = _outcome(model)
    assert _outcome(model, store=store, policy=IntersectionBatchPolicy(cancellation_check=count)) == expected
    total = polls[0]
    assert total >= sum(reused for reused, _ in _counts(store).values())
    for stop in range(1, total+1, 11):
        polls[0] = 0
        kind, message = _outcome(model, store=store, policy=IntersectionBatchPolicy(
            cancellation_check=lambda: count() or polls[0] >= stop))
        assert kind is GeometryError and "cancelled" in message
        assert polls[0] == stop and store._entries == entries


def test_a_cancelled_step_is_not_stored_and_finished_ones_are_right():
    model, _ = _panel()
    expected, polls = _outcome(model), [0]

    def stop_at(limit):
        def check():
            polls[0] += 1
            return polls[0] == limit
        return IntersectionBatchPolicy(cancellation_check=check)
    assert _outcome(model, store=IntersectionReuse(), policy=stop_at(-1)) == expected
    total = polls[0]
    for limit in np.linspace(1, total, 12, dtype=int):
        store = IntersectionReuse()
        polls[0] = 0
        assert "cancelled" in _outcome(model, store=store, policy=stop_at(limit))[1]
        assert sum(getattr(store.report, kind).stored for kind in reuse.KINDS) == len(store)
        assert _outcome(model, store=store) == expected


@pytest.mark.parametrize("change", ["context", "switch", "filter"])
def test_a_callback_that_changes_a_hidden_input_ends_reuse(change):
    from anygeometry.arrangement_geometry import _JUNCTION_BOUNDS
    model, _ = _panel()
    store = IntersectionReuse()
    polls = [0]

    def check():
        polls[0] += 1
        if polls[0] == 60:
            if change == "context":
                _JUNCTION_BOUNDS.set(True)
            elif change == "switch":
                material_arrangement._SEAM_RETRY_ENABLED = False
            else:
                warnings.simplefilter("error")
        return False
    policy = IntersectionBatchPolicy(cancellation_check=check)
    with warnings.catch_warnings():
        try:
            contextvars.copy_context().run(plan_intersections, model, _operands(model), policy=policy, reuse=store)
        finally:
            material_arrangement._SEAM_RETRY_ENABLED = True
    assert "callback" in store.report.declined
    assert store.report.arrangement.stored == 0 and store.report.arrangement.calculated
    _same(model, store)


def test_a_nested_call_does_not_use_the_store_in_use():
    model, _ = _panel()
    other, _ = _panel()
    store = IntersectionReuse()
    seen = []

    def check():
        if not seen:
            seen.append(None)
            seen[0] = _outcome(other, store=store)
            with pytest.raises(IntersectionReuseRefused, match="in use"):
                store.to_bytes()
        return False
    plan = plan_intersections(model, _operands(model), policy=IntersectionBatchPolicy(cancellation_check=check),
                              reuse=store)
    assert encode_intersection_plan(plan, job_id="job") == _outcome(model)
    assert seen[0] == _outcome(other)
    assert store.report.arrangement.calculated


# ---------------------------------------------------------------------------------------------- size and bytes

def test_the_size_is_bounded_and_the_oldest_use_goes_first():
    model, parts = _panel()
    store = IntersectionReuse()
    _same(model, store)
    needed = store.size_bytes
    small = IntersectionReuse(max_bytes=needed)
    _same(model, small)
    first = set(small._entries)
    _move(model, _face_vertices(model, parts["web"]), (.25, 0, 0))
    _same(model, small)
    assert small.size_bytes <= needed
    assert small.size_bytes == sum(len(packet) + reuse._ENTRY_OVERHEAD for _, packet in small._entries.values())
    _same(model, small)
    assert set(small._entries) != first
    for limit in (0, 1000, needed//3):
        tiny = IntersectionReuse(max_bytes=limit)
        for _ in range(2):
            _same(model, tiny)
            assert tiny.size_bytes <= limit
    small.clear()
    assert len(small) == small.size_bytes == 0
    for bad in (-1, 1.5, True, None):
        with pytest.raises(GeometryError):
            IntersectionReuse(max_bytes=bad)


def test_bytes_round_trip_and_damage():
    model, _ = _panel()
    store = IntersectionReuse(max_bytes=10**7)
    _same(model, store)
    data = store.to_bytes()
    copy = IntersectionReuse.from_bytes(data)
    assert copy._entries == store._entries and copy.size_bytes == store.size_bytes and copy.max_bytes == 10**7
    assert copy.to_bytes() == data
    _same(model, copy)
    assert all(calculated == 0 for _, calculated in _counts(copy).values())
    rng = np.random.default_rng(1)
    for position in (0, 5, len(reuse._MAGIC), len(reuse._MAGIC)+40, *rng.integers(0, len(data), 60)):
        damaged = bytearray(data)
        damaged[position] ^= 1 << rng.integers(8)
        with pytest.raises(IntersectionReuseRefused):
            IntersectionReuse.from_bytes(bytes(damaged))
    for bad in (b"", data[:-1], data + b"x", data[:100], bytearray(data), None, "text"):
        with pytest.raises(IntersectionReuseRefused):
            IntersectionReuse.from_bytes(bad)
    import copy as copying
    import pickle
    for call in (pickle.dumps, copying.copy, copying.deepcopy):
        with pytest.raises(TypeError):
            call(store)


def _sealed(body):
    import hashlib
    return reuse._MAGIC + hashlib.sha256(body).digest() + body


def test_bytes_with_a_right_seal_and_wrong_structure_are_refused():
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    body = store.to_bytes()[len(reuse._MAGIC)+32:]
    size = int.from_bytes(body[:4], "big")
    header, entries = json.loads(body[4:4+size]), body[4+size:]

    def made(tail=entries, **changes):
        text = json.dumps(header | changes, sort_keys=True).encode()
        return _sealed(len(text).to_bytes(4, "big") + text + tail)
    assert IntersectionReuse.from_bytes(made())._entries == store._entries
    for bad in (made(schema=2), made(fingerprint="0"*64), made(entries=len(store)-1), made(entries=len(store)+1),
                made(max_bytes=10), made(max_bytes="1"), made(entries[:-1]), made(b"\x09"+entries[1:]),
                _sealed(b""), _sealed(b"\xff\xff\xff\xff{}")):
        with pytest.raises(IntersectionReuseRefused):
            IntersectionReuse.from_bytes(bad)


def test_a_stored_value_that_does_not_decode_is_calculated():
    model, _ = _panel()
    store = IntersectionReuse()
    _same(model, store)
    for key, (kind, packet) in list(store._entries.items()):
        store._entries[key] = kind, b"Gxx" if kind == "axis_face" else b"[[],[]]" if kind != "axis_axis" else b"q"
    _same(model, store)
    assert all(reused == 0 for reused, _ in _counts(store).values())


def test_the_parallel_planner_accepts_the_loaded_module(tmp_path):
    """The planner takes stock of every loaded module and follows the imports of ``plan_intersections``. A list or an
    object as field default in this module, or an import of it there, sent every parallel plan to the serial route."""
    import dis
    from anygeometry import batch_intersections

    def imported(code):
        names = {str(step.argval) for step in dis.get_instructions(code) if step.opname in ("IMPORT_NAME", "IMPORT_FROM")}
        return names.union(*(imported(part) for part in code.co_consts if hasattr(part, "co_code")))
    names = imported(batch_intersections.plan_intersections.__code__)
    assert "existing_material_preparation" in names and not [name for name in names if "intersection_reuse" in name]
    probe = ("import json, anygeometry\n"
             "from anygeometry._planning_ledger import loaded_geometry_ledger\n"
             "rows = loaded_geometry_ledger().rows\n"
             "print(json.dumps({path: row['action'] for path, row in rows.items() if '.intersection_reuse.' in path}))\n")
    environment = {**os.environ, "PYTHONPATH": str(Path(anygeometry.__file__).resolve().parents[1])}
    environment.pop("PYTHONOPTIMIZE", None)
    found = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=environment,
                           cwd=tmp_path, timeout=300)
    assert found.returncode == 0, found.stderr[-2000:]
    actions = json.loads(found.stdout.splitlines()[-1])
    assert actions and "decline" not in actions.values(), actions


def test_only_the_exact_store_class_is_accepted():
    model, _ = _panel()

    class Derived(IntersectionReuse):
        def _opened(self):
            raise AssertionError("code of the argument ran")

    class Foreign:
        _opened = Derived._opened
    for wrong in (Derived(), Foreign(), Foreign, IntersectionReuse, {}, True, 0):
        with pytest.raises(GeometryError, match="reuse must be an IntersectionReuse or None"):
            plan_intersections(model, _operands(model), policy="connect", reuse=wrong)


def test_the_fingerprint_covers_source_and_runtime(monkeypatch, tmp_path):
    base = reuse._fingerprint()
    monkeypatch.setattr(reuse, "_package_digest", lambda: "other")
    assert reuse._fingerprint() != base
    monkeypatch.undo()
    for name, value in (("OPENBLAS_CORETYPE", "Haswell"), ("NPY_DISABLE_CPU_FEATURES", "AVX2")):
        monkeypatch.setenv(name, value)
        assert reuse._fingerprint() != base
        monkeypatch.delenv(name)
    monkeypatch.setattr(np, "__version__", "0")
    assert reuse._fingerprint() != base
    monkeypatch.undo()
    root, files = reuse._package_files()
    assert {"batch_intersections.py", "nurbs_surface_intersection/_bernstein.py"} <= {
        path.relative_to(root).as_posix() for path in files}
    edited = tmp_path/"edited.py"
    edited.write_text("")
    monkeypatch.setattr(reuse, "_LOADED", edited.stat().st_mtime - 10)
    monkeypatch.setattr(reuse, "_package_files", lambda: (tmp_path, [edited]))
    with pytest.raises(IntersectionReuseRefused, match="source file changed"):
        IntersectionReuse().to_bytes()


_CHILD = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[3])
import test_intersection_reuse as t
model = t.from_dict(json.load(open(sys.argv[1])))
store = t.IntersectionReuse.from_bytes(open(sys.argv[2], 'rb').read())
fresh, reused = t._outcome(model), t._outcome(model, store=store)
print(json.dumps([fresh == reused, hashlib.sha256(reused if type(reused) is bytes else repr(reused).encode()).hexdigest(), t._counts(store), hash('seed')]))
"""


@pytest.mark.parametrize("build", [_panel, _pipe_and_plates], ids=["panel", "pipe"])
def test_the_store_in_another_process_with_another_hash_seed(tmp_path, build):
    import hashlib
    model = from_dict(to_dict(build()[0]))
    store = IntersectionReuse()
    expected = _same(model, store)
    (tmp_path/"model.json").write_text(json.dumps(to_dict(model)))
    (tmp_path/"store").write_bytes(store.to_bytes())
    seeds = set()
    for seed in ("1", "77"):
        environment = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(SRC.parent))
        done = subprocess.run([sys.executable, "-c", _CHILD, str(tmp_path/"model.json"), str(tmp_path/"store"),
                               str(Path(__file__).parent)], capture_output=True, text=True, env=environment, timeout=100)
        assert done.returncode == 0, done.stderr
        same, digest, counts, marker = json.loads(done.stdout)
        assert same and digest == hashlib.sha256(expected).hexdigest()
        calculated = {kind for kind, (_, number) in counts.items() if number}
        assert calculated == (set() if build is _panel else {"face_pair"})     # patches next to each other
        seeds.add(marker)
    assert len(seeds) == 2


def _round_upward():
    """Set the processor to round upward; returns the function that restores it. Skips where that is not possible."""
    import ctypes
    try:
        library = ctypes.CDLL("ucrtbase" if os.name == "nt" else None)
        get, put = library.fegetround, library.fesetround
    except (OSError, AttributeError):
        pytest.skip("no access to the rounding mode")
    before = get()
    for mode in (0x200, 0x800, 0x400000):        # Windows, x86, Arm
        if put(mode) == 0 and 1. + float("1e-30") > 1.:
            return lambda: put(before)
        put(before)
    pytest.skip("the rounding mode does not change")


def test_another_rounding_mode_reuses_nothing():
    """Found in review: a plan calculated with rounding to nearest was reused with rounding upward."""
    model = GeometryModel()
    _beam(model, (0, 0, 0), (3, 1, 0))
    _beam(model, (.3, 1, 0), (1.7, -.9, 0))
    store = IntersectionReuse()
    nearest = _outcome(model, store=store)
    restore = _round_upward()
    try:
        assert not reuse._standard_arithmetic()
        fresh = _outcome(model)
        warm = _outcome(model, store=store)
        report = store.report
    finally:
        restore()
    assert warm == fresh and report.axis_axis.reused == 0 and "processor" in report.declined
    assert _outcome(model, store=store) == nearest and store.report.axis_axis.reused == 1


def test_a_callback_that_changes_the_arithmetic_ends_reuse(monkeypatch):
    model, _ = _panel()
    store, polls = IntersectionReuse(), [0]

    def check():
        polls[0] += 1
        if polls[0] == 60:
            monkeypatch.setattr(reuse, "_standard_arithmetic", lambda: False)
        return False
    plan_intersections(model, _operands(model), policy=IntersectionBatchPolicy(cancellation_check=check), reuse=store)
    assert "callback" in store.report.declined


def _denormals(setting):
    """Drop denormal numbers as operands, results or both (Windows only); returns the function that restores it."""
    import ctypes
    if os.name != "nt" or not hasattr(ctypes.CDLL("ucrtbase"), "_controlfp_s"):
        pytest.skip("no access to the setting")
    library, old, mask = ctypes.CDLL("ucrtbase"), ctypes.c_uint(), 0x03000000
    library._controlfp_s(ctypes.byref(old), 0, 0)
    library._controlfp_s(ctypes.byref(ctypes.c_uint()), setting, mask)
    return lambda: library._controlfp_s(ctypes.byref(ctypes.c_uint()), old.value & mask, mask)


@pytest.mark.parametrize("setting", [0x01000000, 0x02000000, 0x03000000])
def test_a_processor_that_drops_denormal_numbers_uses_no_store(setting):
    """Found in review: the three ways to drop them had one key, and a contact differed between them."""
    least = sys.float_info.min
    model = GeometryModel()
    _plate(model, (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0))
    _beam(model, (-least, 0, -1), (1.5*least, 0, 1))
    store = IntersectionReuse()
    plan_intersections(model, _operands(model), policy="connect", reuse=store)
    restore = _denormals(setting)
    try:
        standard = reuse._standard_arithmetic()
        plan_intersections(model, _operands(model), policy="connect", reuse=store)
        report = store.report
    finally:
        restore()
    assert not standard and reuse._standard_arithmetic()
    assert "processor" in report.declined and report.axis_face.reused == 0


def test_the_decimal_settings_of_the_caller_decide_nothing():
    """Found in review: the exact area integral took them over, and its memo of pi kept what it once was."""
    import decimal
    from anygeometry import planar_area
    model = GeometryModel()
    a, b, c, d, via = model.add_points(((0, 0, 0), (8, 0, 0), (8, 5, 0), (0, 5, 0), (9, 2.5, 0)))
    model.add_face([model.add_line(a, b), model.add_arc(b, via, c), model.add_line(c, d), model.add_line(d, a)],
                   surface=Plane((0, 0, 0), (8, 0, 0), (0, 5, 0)))
    _beam(model, (1, 0, 0), (1, 5, 0))
    store = IntersectionReuse()
    expected = _same(model, store)
    trapping = decimal.IEEEContext(32)
    trapping.traps[decimal.Subnormal] = trapping.traps[decimal.Inexact] = True
    for context in (trapping, decimal.Context(prec=5, rounding=decimal.ROUND_UP)):
        with decimal.localcontext(context):
            planar_area._pi.cache_clear()
            assert _outcome(model) == expected and _same(model, store) == expected
        assert _outcome(model) == expected                      # with the memo that was filled in there


def test_a_support_keeps_the_signs_of_its_own_zeros():
    """Found in review: the plan memo gave a cut the support of an equal pipe with other signs of zero."""
    from anygeometry import branch_algebra
    from anygeometry.surfaces import Cylinder

    def model_with(zero):
        model = cylinder(1., 6., circumferential_segments=4)
        for face in list(model.faces):
            surface = model.faces[face].surface
            origin = tuple(zero if value == 0. else value for value in surface.origin)
            model._put_entity("face", replace(model.faces[face], surface=replace(surface, origin=origin)))
        _plate(model, (-3, .2, -4.5), (3, .2, -4.5), (3, .2 + 1e-5, 13), (-3, .2 + 1e-5, 13))
        assert any(isinstance(face.surface, Cylinder) for face in model.faces.values())
        model._model_id = UUID("12345678-1234-5678-1234-567812345678")
        return model
    fresh = {}
    for zero in (0., -0.):
        branch_algebra._cached_poly_plan.cache_clear()
        fresh[zero.hex()] = _outcome(model_with(zero))
    store = IntersectionReuse()
    for zero in (0., -0., 0.):                                  # one memo for all
        assert _outcome(model_with(zero), store=store) == fresh[zero.hex()] == _outcome(model_with(zero))


def test_a_callback_that_replaces_the_tolerance_gets_the_refusal_of_a_call_without_a_store():
    def outcome(options):
        model = GeometryModel()
        _plate(model, (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))
        _plate(model, (0, 0, 0), (1, 0, 0), (1, 1, 1e-8), (0, 1, 1e-8))
        polls = [0]

        def check():
            polls[0] += 1
            if polls[0] == 1:
                model.set_document_settings(tolerance=replace(model.tolerance, angular=1e-7))
            return False
        with pytest.raises(GeometryError) as refusal:
            plan_intersections(model, _operands(model), policy=IntersectionBatchPolicy(cancellation_check=check), **options)
        return str(refusal.value), polls
    store = IntersectionReuse()
    assert outcome({"reuse": store}) == outcome({})
    assert "callback" in store.report.declined


def test_a_callback_may_keep_an_array_in_a_context_variable():
    """Found in review: contexts were compared by value, and two arrays have no truth value."""
    model, _ = _panel()
    variable = contextvars.ContextVar("caller", default=None)

    def check():
        variable.set(np.zeros(3))
        return False
    policy = IntersectionBatchPolicy(cancellation_check=check)

    def run():
        variable.set(np.ones(3))
        return _outcome(model, policy=policy), _outcome(model, policy=policy, store=IntersectionReuse())
    fresh, stored = contextvars.copy_context().run(run)
    assert fresh == stored


def test_a_packet_with_a_number_that_is_not_finite_is_refused():
    import struct
    for value in (float("nan"), float("inf")):
        with pytest.raises(reuse._Unaudited):
            reuse._unpack_pairs(struct.pack("!cdcd", b"f", value, b"f", 0.))
    assert reuse._unpack_pairs(struct.pack("!cdcd", b"f", 1., b"f", 0.)) == ((1., 0.),)


def test_only_what_can_be_read_back_is_packed():
    from fractions import Fraction
    for value in (Fraction(1, 3), np.ones(3), (1., (Fraction(1, 3),))):
        with pytest.raises(reuse._Unaudited):
            reuse._pack(value)
        reuse._digest(value)                     # as part of a key they are fine


@pytest.mark.parametrize("place", ["_put", "_text", "_array"])
def test_no_room_to_remember_a_step_does_not_cost_the_plan(monkeypatch, place):
    model, _ = _panel()
    fresh = _outcome(model)

    def full(*args, **options):
        raise MemoryError
    if place == "_text":
        monkeypatch.setattr(reuse, "json", SimpleNamespace(dumps=full, loads=json.loads))
    else:
        monkeypatch.setattr(IntersectionReuse if place == "_put" else reuse._Encoder, place, full)
    store = IntersectionReuse()
    plan = plan_intersections(model, _operands(model), policy="connect", reuse=store)
    monkeypatch.undo()
    assert encode_intersection_plan(plan, job_id="job") == fresh
