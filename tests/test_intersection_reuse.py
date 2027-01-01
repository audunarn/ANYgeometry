"""``plan_intersections(..., reuse=store)``: the plan or refusal of a call without the store, never an older one."""
import ast
import contextvars
from dataclasses import fields, is_dataclass, replace
from functools import lru_cache
import hashlib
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
from anygeometry import material_arrangement, quadric_algebra, quadric_supports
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


def _sharing(value):
    """For each object of a plan, in the order of a walk through it: the place where this object was met first.

    Objects are those of the store: records, arrays and the tuples that hold one of them, not tuples of numbers."""
    met, places = {}, []

    def walk(item):
        """Whether ``item`` is an object, or holds one."""
        if not isinstance(item, (tuple, np.ndarray)) and not is_dataclass(item):
            return False
        if id(item) in met:
            place, _, held = met[id(item)]
            if held:
                places.append(place)
            return held
        place = len(places)
        places.append(place)
        parts = (item if isinstance(item, tuple) else
                 [getattr(item, field.name) for field in fields(item)] if is_dataclass(item) else ())
        held = any([walk(part) for part in parts]) or not isinstance(item, tuple)
        if not held:
            places.pop()                         # nothing in it left a place
        met[id(item)] = place, item, held
        return held
    walk(value)
    return places


def _forget_plans():
    """The kernel's memos of plans as in a fresh process."""
    from anygeometry import branch_algebra
    for cache in (quadric_algebra._cached_plan, branch_algebra._cached_poly_plan, branch_algebra.directrix_of):
        cache.cache_clear()
    quadric_supports._FIRST_CHOICE.clear()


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
        return plan.content_checksum, exact_projection(plan), _sharing((plan.arrangements, plan.axes, plan.contacts))


def _sha(outcome):
    if type(outcome) is not bytes:               # the projection names types by their address in this process, too
        outcome = re.sub(r"\(\d+, <", "(<", repr(outcome)).encode()
    return hashlib.sha256(outcome).hexdigest()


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
    assert _counts(store)["arrangement"] == (5, 2)                  # the plate that is cut and the new one
    before = _counts(store)["axis_axis"]
    assert before[0] and not before[1]
    _same(model, store)
    assert _counts(store)["arrangement"] == (7, 0)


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


# ------------------------------------------------------------------------------------ cones, extrusions, splines

def _spline(model, *points):
    start, *poles, end = model.add_points(points)
    return model.add_spline(start, poles, end)


def _arc(model, *points):
    return model.add_arc(*model.add_points(points))


def _loose(model):
    """Two plates that cross each other away from the rest; returns the model and the one that the edits move."""
    model._model_id = UUID("12345678-1234-5678-1234-567812345678")
    _plate(model, (20, 0, 0), (22, 0, 0), (22, 2, 0), (20, 2, 0))
    return model, _plate(model, (21, .5, -1), (21, 1.5, -1), (21, 1.5, 1), (21, .5, 1))


def _cone_plates(start=.4, end=.8, z=-1., x=0., turn=0.):
    """A cone cut in circles, in a hyperbola and in an ellipse, with a beam through it."""
    model = cone(start, end, 2., origin=(x, 0, z), circumferential_segments=3,
                 radial_direction=(np.cos(turn), np.sin(turn), 0))
    _plate(model, (-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0))
    _plate(model, (-3, .2, .2), (3, .2, .2), (3, .2, 2), (-3, .2, 2))
    _plate(model, (-2, -2, -.7), (2, -2, -.7), (2, 2, -.4), (-2, 2, -.4))
    _beam(model, (-1.5, -.7, .33), (1.5, .7, .37))
    return _loose(model)


def _cone_pipe(start=.4, end=.8, radius=.2, tip=.2):
    model = cone(start, end, 2., origin=(0, 0, -1), circumferential_segments=3)
    model.insert_model(cone(radius, tip, 4., origin=(-2, 0, .5), axis=(1, 0, 0), radial_direction=(0, 1, 0),
                            circumferential_segments=3) if radius != tip else
                       cylinder(radius, 4., origin=(-2, 0, .5), axis=(1, 0, 0), radial_direction=(0, 1, 0),
                                circumferential_segments=3))
    return _loose(model)


def _walls(bulge=.6, x=0., lean=0., height=2., pole=-.4):
    """Two walls on splines that cross in rulings, a plate across them and a plate along their rulings."""
    model = GeometryModel()
    model.extrude([_spline(model, (x-1, 0, -1), (x-.4, bulge, -1), (x+.4, -.6, -1), (x+1, 0, -1))], (lean, 0, height))
    model.extrude([_spline(model, (x, -1, -1), (x+.5, pole, -1), (x-.5, .4, -1), (x, 1, -1))], (lean, 0, height))
    _plate(model, (-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0))
    _plate(model, (-.7, -2, -2), (-.7, 2, -2), (-.7, 2, 2), (-.7, -2, 2))
    return _loose(model)


def _parabolas(bulge=.8, pole=.9, shift=0.):
    model = GeometryModel()
    model.extrude([_spline(model, (-1, 0, -1), (0, bulge, -1), (1, 0, -1))], (0, 0, 2))
    model.extrude([_spline(model, (shift-.2, -1, .2), (shift, -1, pole), (shift+.4, -1, .2))], (0, 2, 0))
    _plate(model, (-3, -3, -.5), (3, -3, -.5), (3, 3, -.5), (-3, 3, -.5))
    return _loose(model)


def _ellipses(radius=.5, lean=.3, width=.8, lift=.4):
    """Two arcs extruded obliquely, which cross, and a plate across the first."""
    model = GeometryModel()
    half = np.sqrt(.5)
    model.extrude([_arc(model, (radius, 0, -1), (radius*half, radius*half, -1), (0, radius, -1))], (lean, 0, 2))
    model.extrude([_arc(model, (width, -2, 0), (width*half + .1, -2, width*half), (.1, -2, width))], (0, 3, lift))
    _plate(model, (-2, -2, -.5), (2, -2, -.5), (2, 2, -.5), (-2, 2, -.5))
    return _loose(model)


def _loft(rise=.5, x=0.):
    model = GeometryModel()
    model.loft([_arc(model, (x-1, 0, -1), (x, rise, -1), (x+1, 0, -1))],
               [_arc(model, (x-1, 0, 1), (x, rise, 1), (x+1, 0, 1))])
    _plate(model, (-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0))
    return _loose(model)


def _spline_beams(bulge=.6, z=0., tilt=0.):
    """Beams on splines: in a plate, through its edges, through a cone and across other beams."""
    model = cone(.4, .8, 2., origin=(0, 4, -1), circumferential_segments=3)
    _plate(model, (-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0))
    for points in (((-1, 0, z), (-.4, bulge, z), (.4, -.6, z), (1, 0, z)),
                   ((-4, 0, 0), (-2, 5.6, 0), (2, -5.6, 0), (4, 0, tilt)),
                   ((-1, 4.1, -.5), (-.4, 4+bulge, -.2), (.4, 3.4, .7), (1, 4, .5))):
        model.add_member([_spline(model, *points)])
    _beam(model, (-1, .1, 0), (1, -.1, 0))
    return _loose(model)


_CURVED = dict(cone=_cone_plates, cone_pipe=_cone_pipe, cones=lambda **k: _cone_pipe(**{"tip": .3, **k}), walls=_walls,
               parabolas=_parabolas, ellipses=_ellipses, loft=_loft, spline_beams=_spline_beams)

# Changes of the curved part itself: radius, half angle, base curve, direction, position. The identifiers stay.
_VARIANTS = dict(
    cone=[dict(start=.45), dict(end=.75), dict(end=np.nextafter(.8, 1)), dict(z=-.95), dict(x=.05), dict(turn=.01)],
    cone_pipe=[dict(start=.45), dict(end=.85), dict(radius=.21, tip=.21)],
    cones=[dict(end=.85), dict(radius=.21), dict(tip=.31)],
    walls=[dict(bulge=.7), dict(bulge=np.nextafter(.6, 1)), dict(pole=-.3), dict(x=.05), dict(lean=.1),
           dict(height=2.5)],
    parabolas=[dict(bulge=.7), dict(pole=.8), dict(shift=.05)],
    ellipses=[dict(radius=.55), dict(lean=.35), dict(width=.85), dict(lift=.5)],
    loft=[dict(rise=.4), dict(x=.1)],
    spline_beams=[dict(bulge=.7), dict(z=.1), dict(tilt=.5)])

_CURVES = dict(cone={"EllipticArc", "QuadricIntersectionCurve"}, cone_pipe={"QuadricIntersectionCurve"},
               cones={"QuadricIntersectionCurve"}, walls={"BezierPath"}, parabolas={"BezierPath", "BezierQuadricCurve"},
               ellipses={"EllipticArc", "QuadricIntersectionCurve"}, loft={"EllipticArc"}, spline_beams={"BezierPath"})


@lru_cache(maxsize=None)
def _filled(name):
    """(the outcome of a curved model without a store, the bytes of a store filled with it, the counts of a reuse)"""
    model, _ = _CURVED[name]()
    store = IntersectionReuse()
    first = _same(model, store)
    assert not isinstance(first[0], type), first                                  # a plan, not a refusal
    assert all(f".{kind}'" in repr(first[1]) for kind in _CURVES[name])
    assert _outcome(model, store=store) == first
    return first, store.to_bytes(), _counts(store)


@pytest.mark.parametrize("name", _CURVED)
def test_curved_faces_and_spline_beams_are_reused(name):
    first, data, unchanged = _filled(name)
    model, loose = _CURVED[name]()
    assert all(not calculated for _, calculated in unchanged.values())       # also patches of one cone or pipe
    store = IntersectionReuse.from_bytes(data)
    assert _outcome(model, store=store) == first and _counts(store) == unchanged
    _move(model, _face_vertices(model, loose), (.05, 0., 0.))
    assert _same(model, store) != first
    after = _counts(store)
    assert after["face_pair"][1] == 1 and after["arrangement"][1] == 2
    assert after["axis_face"][1] == after["axis_axis"][1] == 0


@pytest.mark.parametrize("name", _CURVED)
def test_an_edit_of_a_curved_part_calculates_it_again(name):
    """One store for models with the same identifiers and another curved part, and back."""
    def calculated(counts):
        return sum(number for _, number in counts.values())
    plain, data, unchanged = _filled(name)
    store, outcomes = IntersectionReuse.from_bytes(data), [plain]
    for change in _VARIANTS[name]:
        outcomes.append(_same(_CURVED[name](**change)[0], store))
        assert calculated(_counts(store)) > calculated(unchanged), change
    assert len({repr(outcome) for outcome in outcomes}) == len(outcomes)
    assert _outcome(_CURVED[name]()[0], store=store) == plain


@pytest.mark.parametrize("name", sorted(_CURVED.keys() - {"spline_beams"}))
def test_other_curved_parts_have_other_keys(name):
    keys = {}
    for change in ({}, *_VARIANTS[name]):
        model, _ = _CURVED[name](**change)
        for face in model.faces:
            domain = model._material_domain(face)
            if type(domain.support) is not Plane:
                content = repr((domain.support, domain.boundaries))
                keys.setdefault(content, set()).add(reuse._digest(reuse._domain_content(domain))[0])
    assert len(keys) > len(_VARIANTS[name])
    assert all(len(found) == 1 for found in keys.values()) and len(set.union(*keys.values())) == len(keys)


def test_a_far_edit_of_a_cone_through_many_decks():
    model = cone(.8, 1.2, 10., circumferential_segments=6)
    for level in range(5):
        z = 1.7*level + .4
        _plate(model, (-3, -3, z), (3, -3, z), (3, 3, z), (-3, 3, z))
    _, loose = _loose(model)
    store = IntersectionReuse()
    plan_intersections(model, _operands(model), policy="connect", reuse=store)
    _move(model, _face_vertices(model, loose), (.05, 0., 0.))
    _same(model, store)
    counts = _counts(store)
    assert counts["face_pair"][0] >= 30 and sum(counts["face_pair"]) == 37        # the rest: neighbours and the edit
    assert counts["arrangement"] == (11, 2) and counts["axis_face"][1] == 0


@pytest.mark.parametrize("seed", range(5))
def test_random_edits_of_models_with_curved_parts(seed):
    rng = np.random.default_rng(seed)
    x, y = rng.integers(-2, 3, 2)/4
    model = cone(*rng.choice([.3, .5, .8], 2, replace=False), 2., origin=(x, 0, -1),
                 circumferential_segments=int(rng.integers(3, 5)))
    kind = seed % 3
    if kind == 0:
        model.extrude([_spline(model, (3, y, -1), (3.5, y+1, -1), (4.5, y-1, -1), (5, y, -1))],
                      (rng.choice([0, .3]), 0, 2))
    elif kind == 1:
        model.extrude([_arc(model, (3, y, -1), (4, y+.5, -1), (5, y, -1))], (rng.choice([.2, .3]), 0, 2))
    else:
        model.extrude([_spline(model, (3, y, -1), (4, y+1, -1), (5, y, -1))], (0, .2, 2))
    _plate(model, (-3, -3, .1), (6, -3, .1), (6, 3, .1), (-3, 3, .1))
    web = _plate(model, (-3, .15, .3), (2, .15, .3), (2, .15, 2), (-3, .15, 2))
    spline = model.add_member([_spline(model, (-2, -1, .1), (-1, y, .1), (1, -y, .5), (2, 1, .1))])
    beam = _beam(model, (-2, .4, .6), (2, .3, .6))
    store, plans, reused, extra = IntersectionReuse(), 0, 0, []
    assert _same(model, store) == _outcome(model, store=store) and _counts(store)["arrangement"][1] == 0
    for step in range(6):
        edit = rng.integers(5)
        if edit == 0:
            _move(model, _face_vertices(model, web), (0, rng.choice([-.1, .1, 1e-10]), 0))
        elif edit == 1:
            _move(model, _member_vertices(model, beam), (0, rng.choice([-.1, .1]), 0))
        elif edit == 2:
            _move(model, _member_vertices(model, spline), (0, 0, rng.choice([-.1, .1])))
        elif edit == 3 and extra:
            model.remove_face(extra.pop())
        else:
            z = .2 + .15*rng.integers(1, 5)
            lean = rng.choice([0, .2])
            extra.append(_plate(model, (-1.5, -2, z), (1.5, -2, z), (1.5, 2, z+lean), (-1.5, 2, z+lean)))
        outcome = _same(model, store)
        plans += not isinstance(outcome[0], type)
        assert store.report.declined is None
        reused += sum(value[0] for value in _counts(store).values())
        if step == 2:
            store = IntersectionReuse.from_bytes(store.to_bytes())
    assert plans > 2 and reused > 50


def _exact_cone():
    """A quarter cone whose corners lie exactly on it, so that its certificate is that of an authored sector."""
    from anygeometry.surfaces import Cone
    model = GeometryModel()
    low = model.add_points(((5, 0, 0), (3, 4, 0), (0, 5, 0)))
    high = model.add_points(((10, 0, 5), (6, 8, 5), (0, 10, 5)))
    model.add_face([model.add_arc(*low), model.add_line(low[2], high[2]), model.add_arc(*high[::-1]),
                    model.add_line(high[0], low[0])],
                   surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 5., 10., 5., 0., np.pi/2))
    _plate(model, (0, -1, 2), (20, -1, 2), (20, 20, 2), (0, 20, 2))
    return model


def test_the_certificate_of_an_exact_cone_is_in_its_key():
    from anygeometry.r4_trim_membership import ConeTrim
    model = _exact_cone()
    store = IntersectionReuse()
    first = _same(model, store)
    assert not isinstance(first[0], type), first
    assert _same(model, store) == first and all(not calculated for _, calculated in _counts(store).values())
    domain = model._material_domain(min(model.faces))
    certificate, boundaries = domain._default_partial_trim
    assert type(certificate) is ConeTrim

    def digest(trim):
        copy = object.__new__(type(domain))
        for item in fields(domain):
            object.__setattr__(copy, item.name, getattr(domain, item.name))
        object.__setattr__(copy, "_default_partial_trim", (trim, boundaries))
        return reuse._digest(reuse._domain_content(copy))[0]
    changes = [{}]
    for item in fields(certificate):
        value = getattr(certificate, item.name)
        changes.append({item.name: value[1:] if type(value) is tuple else
                        replace(value) if item.name == "support" else value + 1})
    assert len({digest(replace(certificate, **change)) for change in changes}) == len(changes) == 10


def _records_of_curved_parts():
    """One object of each kind, with other values for the fields that are no floats or vectors."""
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.branch_algebra import BezierRuledSupport
    from anygeometry.extrusions import BezierDirectrix, EllipseDirectrix
    from anygeometry.quadric_algebra import QuadricSupport, RuledSupport, _aligned, ruled_support
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.surfaces import Cone, ExtrudedSurface
    points = (0., 0., 0.), (1., 2., 0.), (3., 0., 0.)
    ellipse = EllipseDirectrix((0., 0., 0.), (1., 0., 0.), (0., 2., 0.), 0., 1.)
    ruled = RuledSupport((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .5, .25)
    second, other = (_aligned(ruled, QuadricSupport("plane", (0., 0., z), (0., .6, .8))) for z in (1., 2.))
    shift = (1., 0., 0., 1.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)
    return (
        (Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .5, 1., 2., 0., 1.), {}),
        (ExtrudedSurface(BezierDirectrix(points), (0., 0., 2.)), dict(directrix=ellipse)),
        (BezierDirectrix(points), dict(controls=points[::-1])),
        (ellipse, {}),
        (BezierPath(points), dict(controls=points[::-1])),
        (ruled, {}),
        (ruled_support(ExtrudedSurface(ellipse, (0., 0., 2.))), {}),
        (BezierRuledSupport(points, (0., 0., 1.)), dict(controls=points[::-1])),
        (QuadricIntersectionCurve(ruled, second, .1, .5, 1),
         dict(first=replace(ruled, radius=.6), second=other, branch=-1, parameterization="left_square", transform=shift)),
    )


def test_every_field_and_derived_attribute_of_a_curved_part_is_in_its_key():
    kinds = set()
    for value, given in _records_of_curved_parts():
        kinds.add(type(value).__name__)
        record = reuse._record_types()[type(value)]
        assert {item.name for item in fields(value)} == set(record.held)

        def digest(name=None, new=None):
            copy = replace(value)
            if name is not None:
                object.__setattr__(copy, name, new)
            return reuse._digest(copy)[0]
        keys = [digest()]
        for name in (*record.held, *record.derived):
            old = getattr(value, name)
            keys.append(digest(name, given[name] if name in given else old + .125 if type(old) in (float, np.ndarray)
                               else (*old[:-1], old[-1] + .125)))
            if type(old) is np.ndarray or name in ("vector", "u_vector", "origin"):              # other signs of zero
                keys.append(digest(name, -(0. - old) if type(old) is np.ndarray else tuple([-(0. - v) for v in old])))
        assert digest() == keys[0] and len(set(keys)) == len(keys), type(value)
        if hasattr(value, "__dict__"):
            with pytest.raises(reuse._Unaudited):
                digest("added_later", 1)
    assert len(kinds) == 9


def test_the_tables_of_a_directrix_are_not_in_its_key():
    from anygeometry.extrusions import BezierDirectrix
    used, fresh = (BezierDirectrix(((0., 0., 0.), (1., 2., 0.), (3., 0., 0.))) for _ in range(2))
    names = set(vars(used))
    used.invert(np.array([[1., 1., 0.], [2., 1., 0.]]))
    used.invert_one(np.array([1., 1., 0.]))
    assert set(vars(used)) - names == {"_inversion", "_inversion_one"}
    assert set(reuse._record_types()[BezierDirectrix].lazy) == {"_inversion", "_inversion_one"}
    assert reuse._digest(used)[0] == reuse._digest(fresh)[0]


def test_an_axis_that_lies_on_a_face_as_a_whole_stays_the_axis():
    """The part of a spline beam in a plate is the axis object itself, also when it comes from the store."""
    from anygeometry.arrangement_geometry import BezierPath
    model = GeometryModel()
    _plate(model, (-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0))
    model.add_member([_spline(model, (-1, 0, 0), (-.4, .6, 0), (.4, -.6, 0), (1, 0, 0))])
    session = reuse._Session(IntersectionReuse(), TolerancePolicy())
    axis = BezierPath(((-1., 0., 0.), (-.4, .6, 0.), (.4, -.6, 0.), (1., 0., 0.)))
    for counts in ([0, 1], [1, 1]):
        hits, parts = session.axis_face(axis, model._material_domain(min(model.faces)), 1e-9, lambda: None,
                                       lambda: (None, (axis,)))
        assert hits is None and len(parts) == 1 and parts[0] is axis and session.counts["axis_face"][:2] == counts
    store = IntersectionReuse()
    _same(model, store)
    _same(model, store)
    assert _counts(store)["axis_face"] == (1, 0)


def _cone_and_web(zero):
    """A cone and a plate that cuts it in hyperbolas; ``zero`` stands for the zeros of the plate's plane."""
    model = cone(.4, .8, 2., origin=(0, 0, -1), circumferential_segments=3)
    web = _plate(model, (-3, .2, .2), (3, .2, .2), (3, .2, 2), (-3, .2, 2))
    plane = Plane((-3., .2, .2), (6., zero, zero), (zero, zero, 1.8))
    model._put_entity("face", replace(model.faces[web], surface=plane))
    model._model_id = UUID("12345678-1234-5678-1234-567812345678")
    return model


def _two_webs(zeros=(0., -0.)):
    """``_cone_and_web`` with a second web beside the first, on the same plane; each has its own signs of zero."""
    model = _cone_and_web(zeros[0])
    web = _plate(model, (-3, .2, -.9), (3, .2, -.9), (3, .2, -.1), (-3, .2, -.1))
    plane = Plane((-3., .2, .2), (6., zeros[1], zeros[1]), (zeros[1], zeros[1], 1.8))
    model._put_entity("face", replace(model.faces[web], surface=plane))
    return model


@pytest.mark.parametrize("foreign_first", [True, False])
def test_a_store_is_right_for_a_process_that_met_equal_supports_with_other_zeros(foreign_first):
    """The kernel's memos tell 0.0 and -0.0 apart: a plan does not depend on what the process met before, with a store
    as without one, and the steps of one history are right in the other."""
    own, other = _cone_and_web(0.), _cone_and_web(-0.)
    clean = _outcome(own)
    _forget_plans()
    assert _outcome(other) != clean                             # else this shows nothing
    store = IntersectionReuse()
    for foreign in (foreign_first, not foreign_first):
        for options in (dict(store=store), {}):
            _forget_plans()
            if foreign:
                _outcome(other)
            assert _outcome(own, **options) == clean
    assert _counts(store)["face_pair"][0] and _counts(store)["arrangement"][1] == 0


def test_a_store_is_right_whichever_plans_the_kernel_forgets():
    """Found in review: the plan of an equal web with other zeros is the oldest of a full memo."""
    own, other = _cone_and_web(0.), _cone_and_web(-0.)
    store = IntersectionReuse()
    clean = _same(own, store)
    for reused in (None, IntersectionReuse(), store):
        _forget_plans()
        _outcome(other)
        first = quadric_algebra.RuledSupport((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .5, .25)
        for level in range(1, 512):
            quadric_algebra.get_plan(first, quadric_algebra.QuadricSupport("plane", (0., 0., float(level)), (0., 0., 1.)))
        assert quadric_algebra._cached_plan.cache_info().currsize == 512
        assert _outcome(own, store=reused) == clean


def test_a_table_that_a_reused_step_did_not_build_can_raise():
    """The accepted difference where NumPy errors raise (found in review, documented): the table that inverts a
    directrix underflows when it is first needed. It is no difference of a value, and none without such a setting."""
    from anygeometry.branch_algebra import BezierRuledSupport, directrix_of
    from anygeometry.extrusions import BezierDirectrix
    from anygeometry.quadric_algebra import number_bits
    from anygeometry.surfaces import ExtrudedSurface
    tiny, model = 1.234567890123456e-306, GeometryModel()
    for controls, vector in ((((-1., 2., 1.), (tiny, 2.8, 1.), (2., 2., 1.)), (0., 0., 2.)),
                             (((-.2, 1., 2.2), (.01, 1., 2.9), (.4, 1., 2.2)), (0., 2., 0.))):
        model.extrude([_spline(model, *controls)], vector)
        surface = ExtrudedSurface(BezierDirectrix(controls), vector)
        surface.directrix.invert_one((0., 0., 0.))
        face = max(model.faces)
        model._put_entity("face", replace(model.faces[face], surface=surface))
    _plate(model, (20, 1, 1), (22, 1, 1), (22, 3, 1), (20, 3, 1))
    _plate(model, (21, 2, 1), (23, 2, 1), (23, 4, 1), (21, 4, 1))
    ruled = BezierRuledSupport.from_surface(model.faces[min(model.faces)].surface)

    def outcome(warm, **options):
        directrix_of.cache_clear()
        if warm:
            with np.errstate(under="ignore"):
                directrix_of(ruled, number_bits(ruled)).invert_one((0., 0., 0.))
        try:
            return _outcome(model, **options)
        except FloatingPointError as error:
            return type(error), str(error)
    store = IntersectionReuse()
    with np.errstate(under="raise"):
        plan = outcome(True)
        assert plan[0] is not FloatingPointError and outcome(True, store=store) == plan
        assert store.report.declined is None and len(store)
        assert outcome(False)[0] is FloatingPointError and outcome(False, store=store) in (plan, outcome(False))
    entries = len(store)
    ordinary = outcome(False)
    assert ordinary == plan == outcome(False, store=store)
    assert len(store) > entries                  # the error state is part of the keys


def test_a_packet_holds_its_result_only():
    """Found in review: a mark before each packet made a full store forget steps that it had kept."""
    model, store = _panel()[0], IntersectionReuse()
    _same(model, store)
    for kind, packet in store._entries.values():
        if kind in ("face_pair", "arrangement"):
            assert json.dumps(json.loads(packet), separators=(",", ":")).encode() == packet
        else:
            assert packet[:1] in ((b"H", b"L", b"G") if kind == "axis_face" else (b"", b"f", b"n"))
    exact = IntersectionReuse(max_bytes=store.size_bytes)
    for _ in range(2):
        _same(model, exact)
    assert len(exact) == len(store) and all(not calculated for _, calculated in _counts(exact).values())


def test_the_comparison_of_shared_objects_sees_where_they_are():
    from anygeometry.arrangement_geometry import BezierPath
    a, b = (BezierPath(((0., 0., 0.), (1., 0., 0.))) for _ in range(2))
    assert len({tuple(_sharing(value)) for value in ((a, a, b), (a, b, a), (a, b, b), (a, a, a), (a, b))}) == 5
    row = (a,)
    same, other = (row, row), (row, tuple([a]))
    assert exact_projection(same) == exact_projection(other) and reuse._pack(same) != reuse._pack(other)
    assert _sharing(same) != _sharing(other)
    numbers = (1., 2.)                           # values, wherever they are held
    assert _sharing((numbers, numbers, a)) == _sharing((numbers, tuple([1., 2.]), a))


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
        session.face_pair(one, other, GeometryModel(), 1e-9, (1e-9, 1e-9), lambda: None, lambda model, points: ())
        keys.update(store._entries)
    assert len(keys) == 3


def test_the_declarations_of_all_audited_types_are_the_reviewed_ones():
    """A field added to one of them leaves the type out: its steps are calculated until the field is reviewed."""
    assert len(reuse._record_types()) == 34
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


def _shell(kind, *, seam=False):
    """Six patches side by side on one pipe or cone, on no common sheet, and a beam far from them.

    The surface of a ``pipe`` patch is the whole pipe and more, as importers store it; ``rectangles`` have their own."""
    from anygeometry.entities import EntityRef
    from anygeometry.surfaces import Cylinder
    model = (cone(1., 2., 2., circumferential_segments=6) if kind == "cone" else
             cylinder(1., 2., circumferential_segments=6))
    faces = tuple(model.faces)
    for sheet in list(model.sheets):
        model.remove_sheet(sheet)
    if kind == "pipe":
        for number, face in enumerate(faces):
            surface = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 4., (number - 1)*np.pi/3, 2*np.pi)
            model._put_entity("face", replace(model.faces[face], surface=surface))
    if seam:
        shared, = {use.edge for use in model.faces[faces[0]].loop} & {use.edge for use in model.faces[faces[1]].loop}
        model.tag(EntityRef("edge", shared), "intersection_decomposition_seam")
    return model, faces, _beam(model, (9, 9, 9), (10, 9, 9))


def _counted_pairs(monkeypatch):
    """The pairs of faces that are calculated from now on, with their curves; attempts that stop are not counted."""
    from anygeometry import batch_intersections as batch
    real, calls = batch._pair_paths, []

    def counted(first, second, *args, **options):
        curves = real(first, second, *args, **options)
        calls.append((first.face_id, second.face_id, len(curves)))
        return curves
    monkeypatch.setattr(batch, "_pair_paths", counted)
    return calls


@pytest.mark.parametrize("kind, on_one_sheet", [("pipe", False), ("pipe", True), ("cone", False), ("cone", True),
                                                ("rectangles", True)])
def test_patches_of_one_shell_are_calculated_once(kind, on_one_sheet, monkeypatch):
    calls = _counted_pairs(monkeypatch)
    model, faces, beam = _shell(kind)
    if on_one_sheet:
        model.add_sheet(faces)
    store = IntersectionReuse()
    first = _outcome(model, store=store)
    assert not isinstance(first[0], type), first
    pairs = len(calls)
    assert pairs >= len(faces) and store.report.face_pair == reuse.ReuseCount(0, pairs, pairs)
    calls.clear()
    _move(model, _member_vertices(model, beam), (0., 0., 1.))
    changed = _outcome(model, store=store)
    assert not calls and store.report.face_pair == reuse.ReuseCount(pairs, 0, 0)
    assert changed == _outcome(model) != first and len(calls) == pairs


@pytest.mark.parametrize("kind", ["pipe", "cone"])
def test_the_sheet_of_two_patches_is_in_the_key(kind, monkeypatch):
    """A tagged seam between two patches is a crossing if they are on two sheets, and none within one sheet."""
    model, faces, _ = _shell(kind, seam=True)
    calls, store = _counted_pairs(monkeypatch), IntersectionReuse()
    found, sheets = {}, []
    for on_one_sheet in (False, True):
        for sheet in sheets:
            model.remove_sheet(sheet)
        sheets = [model.add_sheet(group) for group in ([faces] if on_one_sheet else [[face] for face in faces])]
        fresh = _outcome(model)
        found[on_one_sheet] = sum(number for *_, number in calls)
        pairs = len(calls)
        calls.clear()
        assert _outcome(model, store=store) == fresh
        assert len(calls) == pairs                                          # nothing of the other answer is taken
        calls.clear()
    assert found[False] == found[True] + 1
    for sheet in sheets:
        model.remove_sheet(sheet)
    _same(model, store)
    assert store.report.face_pair == reuse.ReuseCount(pairs, 0, 0)


@pytest.mark.parametrize("warm", [False, True])
def test_a_callback_that_takes_the_sheet_away_during_a_pair_gets_the_plan_without_a_store(warm, monkeypatch):
    """Found in review: the sheet was read before the pair, but the callback is asked before a calculation reads it."""
    from anygeometry import batch_intersections as batch
    model, faces, _ = _shell("pipe", seam=True)
    sheet = model.add_sheet(faces)
    state = dict(depth=0, away=None, done=True)

    def check():
        if state["depth"] and not state["done"]:                            # asked for the first time within the pair
            state.update(done=True, away=model.transaction())
            state["away"].__enter__()
            model.remove_sheet(sheet)
        return False

    def within(real, place):
        def step(*args, **options):
            if tuple(face.face_id for face in args[place:place + 2]) != faces[:2]:
                return real(*args, **options)
            state["depth"] += 1
            try:
                return real(*args, **options)
            finally:
                state["depth"] -= 1
                if state["away"] is not None and not state["depth"]:        # the sheet is back after the pair
                    away, state["away"] = state["away"], None
                    away.__exit__(GeometryError, GeometryError("back"), None)
        return step
    monkeypatch.setattr(batch, "_pair_paths", within(batch._pair_paths, 0))
    monkeypatch.setattr(reuse._Session, "face_pair", within(reuse._Session.face_pair, 1))

    def outcome(store=None):
        state["done"] = False
        answer = _outcome(model, store=store, policy=IntersectionBatchPolicy(cancellation_check=check))
        assert state["done"] and sheet in model.sheets
        return answer
    plain, fresh, store = _outcome(model), outcome(), IntersectionReuse()
    assert fresh != plain
    if warm:
        assert _outcome(model, store=store) == plain
    assert outcome(store) == fresh
    assert _outcome(model, store=store) == plain                            # nothing of it was stored


@pytest.mark.parametrize("kind", ["pipe", "rectangles"])
@pytest.mark.parametrize("warm", [False, True])
def test_a_callback_that_changes_the_sheets_for_a_while_leaves_no_wrong_stored_pair(kind, warm):
    """Its own plan may depend on how often it is asked (module text, "Cancellation"); later calls may not."""
    model, faces, _ = _shell(kind, seam=True)
    faces = faces[:2]
    sheet, operands = model.add_sheet(faces), [model.handle("face", face) for face in faces]
    plain = _outcome(model, operands=operands)

    def call(store, first, last=None):
        asked, away = [0], []

        def back():
            if away:
                away.pop().__exit__(GeometryError, GeometryError("back"), None)

        def check():
            asked[0] += 1
            if asked[0] == first:
                away.append(model.transaction())
                away[0].__enter__()
                model.remove_sheet(sheet)
            if asked[0] == last:
                back()
            return False
        try:
            return _outcome(model, store=store, operands=operands, policy=IntersectionBatchPolicy(cancellation_check=check))
        finally:
            back()
    for first in range(3, 13):
        store = IntersectionReuse()
        if warm:
            assert _outcome(model, store=store, operands=operands) == plain
        call(store, first, first + 1 + first % 3)
        assert _outcome(model, store=store, operands=operands) == plain
    refused = [call(store, 5) for store in (None, IntersectionReuse())]     # not put back before the call ends
    assert refused[0] == refused[1] and "changed" in str(refused[0])


def test_rectangles_that_touch_on_no_common_sheet_are_not_stored(monkeypatch):
    """Their proof reads the faces of the model. That is noticed also when a handler on the way loses the exception."""
    from anygeometry import batch_intersections as batch
    model, faces, _ = _shell("rectangles")
    store = IntersectionReuse()
    for lost in (False, True):
        if lost:
            real = batch._certified_empty

            def swallowed(*args):
                try:
                    return real(*args)
                except BaseException:
                    return False
            monkeypatch.setattr(batch, "_certified_empty", swallowed)
        for _ in range(2):
            _same(model, store)
            assert store.report.face_pair == reuse.ReuseCount(0, len(faces), 0)


def test_a_joined_sheet_leaves_the_other_pairs_stored():
    model, faces, _ = _shell("pipe")
    ends = model.add_points(((-3, -3, .4), (3, -3, .4), (3, 3, .4), (-3, 3, .4), (3, 4, 1.4), (-3, 4, 1.4)))
    shared = model.add_line(ends[2], ends[3])                            # a plate across the pipe and one beside it
    plates = [model.add_face([shared, *(model.add_line(a, b) for a, b in zip(loop, loop[1:]))]) for loop in (
        (ends[3], ends[0], ends[1], ends[2]), (ends[3], ends[5], ends[4], ends[2]))]
    store = IntersectionReuse()
    _same(model, store)
    pairs = store.report.face_pair.calculated
    model.add_sheet(plates, orientations=(1, -1))
    _same(model, store)
    assert store.report.face_pair == reuse.ReuseCount(pairs, 0, 0)
    model.add_sheet(faces)
    _same(model, store)
    count = store.report.face_pair
    assert count.calculated == len(faces) and count.reused == pairs - len(faces) > 0


def test_an_overlap_on_one_shell_is_refused_every_time():
    model, faces, _ = _shell("pipe")
    model._put_entity("face", replace(model.faces[faces[0]], id=max(model.faces) + 1))
    store = IntersectionReuse()
    for _ in range(2):
        kind, message = _same(model, store)
        assert issubclass(kind, GeometryError) and "overlap" in message
        assert store.report.face_pair.calculated == store.report.face_pair.stored + 1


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
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.nurbs import NurbsCurve
    from anygeometry.material_arrangement import ArrangementPath, SourceStationPath
    line = LinePath((0., 0., 0.), (1., 0., 0.))
    reuse._digest(ArrangementPath(line))
    for path in (ArrangementPath(line, event=object()),
                 SourceStationPath(line, identity_curve=line, endpoint_stations=()),
                 ArrangementPath(NurbsCurve(1, (0., 0., 1., 1.), (line.start, line.end)))):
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


def test_the_pair_step_reads_nothing_of_the_model_but_its_tolerance_and_the_sheet():
    for sheets in ([True], [False], [True, False]):
        view = reuse._PairModel(GeometryModel(), iter(sheets).__next__, sheets[0])
        assert view.tolerance == TolerancePolicy() and not view.touched
        assert [view.one_sheet for _ in sheets] == sheets and view.changed == (len(sheets) > 1) and not view.touched
    view = reuse._PairModel(GeometryModel())                                     # the key does not hold it
    for read in (lambda: view.one_sheet, lambda: view.faces, lambda: getattr(view, "x", None), lambda: hasattr(view, "sheets")):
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
    names = imported(batch_intersections.plan_intersections.__code__) | imported(batch_intersections._plan_by_route.__code__)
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
import json, sys
sys.path.insert(0, sys.argv[3])
import test_intersection_reuse as t
model = t.from_dict(json.load(open(sys.argv[1])))
store = t.IntersectionReuse.from_bytes(open(sys.argv[2], 'rb').read())
fresh, reused = t._outcome(model), t._outcome(model, store=store)
print(json.dumps([fresh == reused, t._sha(reused), t._counts(store), hash('seed')]))
"""


@pytest.mark.parametrize("build", [_panel, _pipe_and_plates, lambda: _CURVED["cone"](), lambda: _CURVED["ellipses"]()],
                         ids=["panel", "pipe", "cone", "ellipses"])
def test_the_store_in_another_process_with_another_hash_seed(tmp_path, build):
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
        assert same and digest == _sha(expected)
        assert not any(number for _, number in counts.values())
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
