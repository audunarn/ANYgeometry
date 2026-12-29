"""Points on trimmed cylinder and cone faces are answered from the kept pieces of the exact walk (``r4_walk_tree``).

The reference is always the walk itself: the same query with the kept pieces (and the boxes of ``r4_loop_cover``) set aside.
Every compared answer is bit for bit, refusals and their texts included, and no difference is accepted.
"""

import copy
import dataclasses
import gc
import json
import os
import math
import pickle
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from anygeometry import ConnectionIntent, EntityRef, GeometryError, GeometryModel, apply_intersections, from_dict
from anygeometry import plan_intersections, to_dict
from anygeometry import exact_predicates as ep
from anygeometry import r4_angular_loop as al
from anygeometry import r4_loop_cover as lc
from anygeometry import r4_walk_tree as wt
from anygeometry.curves import Arc
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc
from anygeometry.generators import cone, cylinder
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.surfaces import Cone, Cylinder

try:
    from tests import test_r4_loop_cover as base
except ImportError:
    import test_r4_loop_cover as base

native_classes = base.native_classes
counting, outcome, panel = base.counting, base.outcome, base.panel


def walked(monkeypatch, model, face, points):
    """The outcomes of the exact walk."""
    with monkeypatch.context() as patch:
        for cls in (lc.CoverUse, wt.TreeUse):
            patch.setattr(cls, "of", classmethod(lambda cls, model, face_id: None))
        return [outcome(model, face, point) for point in points]


def verdicts(model, face, uv):
    """The walk's own answer per loop, where a refusal is its text."""
    domain = model._material_domain(face)
    partial, tolerance, found = domain._default_partial_trim, model.tolerance.length, []
    for index, loop in enumerate(domain.boundaries):
        bound = al.AngularLoop.bind(domain._stored_angular_chart(), loop) if partial is None else partial[0].classifiers[index]
        try:
            found.append(bound.classify(uv, tolerance))
        except GeometryError as error:
            found.append(str(error))
    return found


def agrees(model, face, uv, answer):
    """Whether an answer of the pieces is one the walk gives: never for a refusal or a point on the boundary."""
    outer, *holes = verdicts(model, face, uv)
    if answer:
        return outer == "Interior" and set(holes) <= {"Exterior"}
    first = next((hole for hole in holes if hole != "Exterior"), None)
    return outer == "Exterior" or outer == "Interior" and first == "Interior"


def tree_of(model, face):
    held = model._material_domain_cache.get(("tree", face))
    return None if held is None else held[1]


def feet(model, face, points):
    return [tuple(map(float, model._builtin_projection_uv_many(model.faces[face].surface, np.reshape(point, (1, 3)))[0][0]))
            for point in points]


def quick_edges(monkeypatch):
    """The search for the nearest edge point is not under test and can take seconds: it gives a point 9 away, never a foot."""
    monkeypatch.setattr(GeometryModel, "_closest_face_boundary_point",
                        lambda self, face, point: np.array(point, dtype=float)+(3., 5., 7.))


def sector(sweep=2.4, start=-.3, **shape):
    """A panel of a partial cylinder chart: rulings and tilted arcs, walked by ``AuthoredAngularLoops``."""
    model, face, world = panel(**shape)
    model._faces[face] = dataclasses.replace(
        model._faces[face], surface=dataclasses.replace(model._faces[face].surface, start_angle=start, sweep_angle=sweep))
    return model, face, world


def with_hole(model, face, shape=dict(first=.7, last=1.), levels=(.85, 1.15)):
    """The same face with a hole of the same kind of trim."""
    other, inner, _ = panel(**shape, levels=levels, slopes=(.1, -.1))
    points = {vertex: model.add_point(*map(float, other.vertices[vertex].position)) for vertex in other.vertices}
    uses = []
    for use in other.faces[inner].loop:
        edge = other.edges[use.edge]
        made = (model.add_line(points[edge.start], points[edge.end]) if type(edge.curve).__name__ == "Straight" else
                model.add_curve(points[edge.start], points[edge.end], edge.curve))
        uses.append(OrientedEdge(made, use.forward))
    model._faces[face] = dataclasses.replace(model._faces[face], holes=(tuple(uses),))


def _cut(first, *others):
    for other in others:
        first.insert_model(other) if isinstance(other, GeometryModel) else first.add_plate(first.add_points(other))
    plan = plan_intersections(first, sorted(first.faces), policy=ConnectionIntent.CONNECT)
    apply_intersections(first, plan, policy=ConnectionIntent.CONNECT)
    return to_dict(first)


@pytest.fixture(scope="module")
def documents():
    """Walls cut by a cylinder, a cone and a plane."""
    tilt = math.cos(.26), 0., math.sin(.26)
    return {
        "cylinder and cylinder": _cut(
            cylinder(1., 6., origin=(0, 0, -3.), circumferential_segments=3),
            cylinder(.6, 3., axis=(1, 0, 0), radial_direction=(0, 1, 0), circumferential_segments=3)),
        "cone and cylinder": _cut(
            cone(1.5, .5, 3., origin=(0, 0, -1.5), circumferential_segments=4),
            cylinder(.3, 3., origin=(0, .1, 0), axis=tilt, radial_direction=(0, 1, 0), circumferential_segments=4)),
        "cone and plate": _cut(
            cone(1.2, 0., 3., origin=(0, 0, -1.5), circumferential_segments=4),
            [(-2.8, -3, .6), (2.8, -3, -1.4), (2.8, 3, -1.4), (-2.8, 3, .6)]),
    }


def cut_faces(model, count=None):
    curved = EllipticArc, CylinderIntersectionCurve, QuadricIntersectionCurve
    found = [face for face, record in model.faces.items() if type(record.surface) in (Cylinder, Cone)
             and any(type(model.edges[use.edge].curve) in curved for use in record.loop)]
    return found if count is None else found[::max(1, len(found)//count)][:count]


def scatter(model, face, random, count):
    """Points over and around a face, on and off its surface, on its edges and at 1e-12 to 0.3 from them."""
    record, surface = model.faces[face], model.faces[face].surface
    uses = [use.edge for loop in (record.loop, *record.holes) for use in loop]
    rim = np.concatenate([model.sample_edge(edge, np.linspace(0, 1, 9)) for edge in uses])
    uv = np.array([surface.local_uv(point) for point in rim])
    low, high = uv.min(0), uv.max(0)
    made = []
    for index in range(count):
        if index % 2:
            u, v = np.clip(low+(high-low)*random.uniform(-.1, 1.1, 2), 0, 1)
            made.append(np.asarray(surface.evaluate(float(u), float(v)))+random.choice((0., .05))*random.normal(size=3))
        else:
            t = random.choice((0., 1., .5, random.random(), random.random()))
            point = model.sample_edge(uses[random.integers(len(uses))], np.array((t,)))[0]
            step = random.normal(size=3)
            made.append(point+step/np.linalg.norm(step)*random.choice((0., 1.))*10**random.uniform(-12, -.5))
    return made


def compare(monkeypatch, model, face, points):
    """Every answer twice against the walk; returns how many of the feet the pieces decide."""
    quick_edges(monkeypatch)
    expected = walked(monkeypatch, model, face, points)
    for _ in range(2):
        assert [outcome(model, face, point) for point in points] == expected
    tree = tree_of(model, face)
    assert type(tree) is wt.WalkTree
    answers = [(uv, tree.holds(*uv)) for uv in feet(model, face, points)]
    known = [(uv, answer) for uv, answer in answers if answer is not None]
    assert all(agrees(model, face, np.array(uv), answer) for uv, answer in known[::3])
    return len(known)


@pytest.fixture(autouse=True)
def nothing_shared_is_changed():
    yield
    assert GeometryModel().tolerance.length == 1e-9


# ---------------------------------------------------------------- the same answers


@pytest.mark.parametrize("name", list(base.SHAPES))
def test_full_turn_panels_answer_as_the_walk(monkeypatch, name):
    monkeypatch.setattr(lc.CoverUse, "of", classmethod(lambda cls, model, face_id: None))
    model, face, _ = panel(**base.SHAPES[name])
    decided = compare(monkeypatch, model, face, scatter(model, face, np.random.default_rng(5), 40))
    assert decided >= 14


SECTORS = {
    "plain": {}, "negative sweep": dict(sweep=-2.4, start=2.1), "reversed loop": dict(reverse=True),
    "tilted and far": dict(tilt=.7, origin=(1500., -900., 300.)), "wide": dict(sweep=6.2, start=-1.),
    "close to both seams": dict(start=.25, sweep=1.2), "many arcs": dict(pieces=(3, 2)),
}


@pytest.mark.parametrize("name", SECTORS)
def test_sectors_answer_as_the_walk(monkeypatch, name):
    model, face, _ = sector(**SECTORS[name])
    assert compare(monkeypatch, model, face, scatter(model, face, np.random.default_rng(7), 60)) >= 25


@pytest.mark.parametrize("full", [False, True])
def test_a_hole_is_asked_after_the_outer_loop(monkeypatch, full):
    model, face, world = panel() if full else sector()
    with_hole(model, face)
    points = [world(.85, 1.), world(.5, 1.), world(.85, .7), world(2., 1.), *scatter(model, face, np.random.default_rng(3), 60)]
    assert compare(monkeypatch, model, face, points) >= 25
    tree = tree_of(model, face)
    assert [tree.holds(*uv) for uv in feet(model, face, points[:4])] == [False, True, True, False]
    # A point outside the outer loop never asks the hole, whose own refusal the walk would not meet either.
    fresh = wt.WalkTree(tree.support, tree.bounds, tree.tolerance)
    assert fresh.holds(*feet(model, face, [world(2., 1.)])[0]) is False and 1 not in fresh.loops


@pytest.mark.parametrize("name", ["cylinder and cylinder", "cone and cylinder", "cone and plate"])
def test_cut_walls_answer_as_the_walk(monkeypatch, documents, name):
    model = from_dict(documents[name])
    random, decided, asked = np.random.default_rng(11), 0, 0
    for face in cut_faces(model, 4):
        points = scatter(model, face, random, 14)
        decided += compare(monkeypatch, model, face, points)
        asked += len(points)
    assert decided >= .4*asked


@pytest.mark.parametrize("name", ["cone and cylinder", "cone and plate"])
def test_cut_walls_on_a_full_turn_chart_and_reversed(monkeypatch, documents, name):
    model = from_dict(documents[name])
    face = next(f for f in cut_faces(model) if type(model.faces[f].surface) is Cone)
    record = model.faces[face]
    for sweep, loop in ((math.tau, record.loop), (-math.tau, tuple(
            OrientedEdge(use.edge, not use.forward) for use in reversed(record.loop)))):
        model._faces[face] = dataclasses.replace(
            record, surface=dataclasses.replace(record.surface, sweep_angle=sweep), loop=loop)
        assert compare(monkeypatch, model, face, scatter(model, face, np.random.default_rng(2), 20)) >= 6


def test_many_points_at_once_answer_as_one_by_one(monkeypatch, documents):
    model = from_dict(documents["cone and plate"])
    face = cut_faces(model)[0]
    points = np.array(scatter(model, face, np.random.default_rng(1), 40))
    quick_edges(monkeypatch)
    expected = walked(monkeypatch, model, face, points)
    for _ in range(2):
        found = model.project_to_face_many(face, points)
        assert [(p.tobytes(), uv.tobytes(), float(d).hex()) for p, uv, d in zip(*found)] == expected


# ---------------------------------------------------------------- the work


def test_the_third_point_needs_no_walk_and_no_domain(monkeypatch, documents):
    from anygeometry.material_arrangement import MaterialDomain
    model = from_dict(documents["cylinder and cylinder"])
    quick_edges(monkeypatch)
    face = cut_faces(model)[0]
    surface, points = model.faces[face].surface, []
    domain = model._material_domain(face)
    for u in np.linspace(.03, .97, 9):
        for v in np.linspace(.03, .97, 9):
            points.append(np.asarray(surface.evaluate(float(u), float(v))))
    outcome(model, face, points[0])
    with counting() as walks:
        for point in points:
            outcome(model, face, point)
    assert len(walks) <= 3
    tree = tree_of(model, face)
    clear = [point for point, uv in zip(points, feet(model, face, points)) if tree.holds(*uv) is not None]
    assert len(clear) > 70
    answers = {tree.holds(*uv) for uv in feet(model, face, clear)}
    assert answers == {True, False}
    assert all(domain.contains_uv(np.array(uv), model.tolerance.length, boundary=False) is tree.holds(*uv)
               for uv in feet(model, face, clear)[::9])
    monkeypatch.setattr(MaterialDomain, "from_model", None)
    for point in clear:
        outcome(model, face, point)


def test_faces_that_are_not_walked_this_way_are_looked_at_once(monkeypatch):
    model = cylinder(1., 3., circumferential_segments=6)
    face = sorted(model.faces)[0]
    point = model.faces[face].surface.evaluate(.4, .5)
    for _ in range(3):
        model.project_to_face(face, point)
    assert tree_of(model, face) is False
    monkeypatch.setattr(wt, "content", None)
    model.project_to_face(face, point)


@pytest.mark.parametrize("make", ["cylinder", "cone"])
def test_a_plain_sector_pays_nothing_after_its_first_query(monkeypatch, make):
    """A sector between arcs is not walked by angle: the domain tells it at the first query, and later ones ask nothing."""
    from anygeometry.generators import cone, cylinder
    model = (cylinder(1., 3., circumferential_segments=8) if make == "cylinder" else
             cone(1.5, .5, 3., circumferential_segments=6))
    face = next(iter(model.faces))
    points = [model.faces[face].surface.evaluate(*q) for q in ((.5, .5), (.2, .9), (0., .5))]
    expected = walked(monkeypatch, model, face, points)
    model._material_domain_cache.clear()
    asked, content = [], wt.content
    monkeypatch.setattr(wt, "content", lambda *given: asked.append("content") or content(*given))
    assert outcome(model, face, points[0]) == expected[0] and asked == ["content"] and tree_of(model, face) is False

    def never(*_args):
        raise AssertionError("asked again")
    monkeypatch.setattr(wt, "content", never)
    monkeypatch.setattr(wt, "walks_plainly", never)
    assert [outcome(model, face, point) for point in points] == expected


class _Shut(GeometryModel):
    """A subclass that lets nothing private be read while it is shut."""
    shut = ()

    def __getattribute__(self, name):
        if name in _Shut.shut:
            raise AttributeError(f"{name} is unavailable in this scope")
        return super().__getattribute__(name)


@pytest.mark.parametrize("make", ["sector", "panel"])
def test_nothing_of_a_model_is_read_before_its_type_is_known(monkeypatch, make):
    """Main's route reads the private cache of a subclass only where it keeps a domain: not inside a transaction."""
    quick_edges(monkeypatch)
    model, face, world = sector() if make == "sector" else panel()
    expected = outcome(model, face, world(.8, 1.))
    model.__class__ = _Shut
    try:
        with model.transaction():
            _Shut.shut = "_material_domain_cache",
            assert outcome(model, face, world(.8, 1.)) == expected
        _Shut.shut = tuple(vars(model))
        assert wt.TreeUse.of(model, face) is None
    finally:
        _Shut.shut = ()


def test_a_face_noted_as_not_walked_is_asked_again_under_another_tolerance(monkeypatch):
    """The note holds the tolerance it was made under, and no domain that main's route has replaced since."""
    from anygeometry.generators import cylinder
    quick_edges(monkeypatch)
    model, face, world = sector(radius=100., height=200., levels=(50., 150.), slopes=(20., -20.))
    policy, point = model.tolerance, world(.8, 100.)
    model.set_document_settings(tolerance=dataclasses.replace(policy, length=1.))
    outcome(model, face, point)
    assert tree_of(model, face) is False                    # no pieces under so wide a band
    model.set_document_settings(tolerance=policy)
    assert [outcome(model, face, point) for _ in range(2)] == walked(monkeypatch, model, face, [point]*2)
    assert type(tree_of(model, face)) is wt.WalkTree
    plain = cylinder(1., 3., circumferential_segments=8)
    face = next(iter(plain.faces))
    plain.project_to_face(face, plain.faces[face].surface.evaluate(.5, .5))
    entry = plain._material_domain_cache["tree", face]
    assert entry[0] is plain.tolerance and entry[1] is False and entry[3] is None


@pytest.mark.parametrize("change", ["nothing", "other tag", "point of A", "point of B", "radius of A", "radius of B", "remove B",
                                    "slot of A on B"])
def test_a_saved_setup_left_on_another_face_costs_only_time(monkeypatch, change):
    """The kept pieces answer without a domain, so the model's one saved setup (key -1) stays where main's route would have moved
    it. It is used only for the very face, revision and tolerance it was made for, and only when a bitwise fingerprint of every
    stored input agrees: the walk after it gives main's answers."""
    quick_edges(monkeypatch)

    def two():
        model, first, world = panel()
        other, _, _ = panel()
        before, up = set(model.faces), np.eye(4)
        up[2, 3] = 4.
        model.insert_model(other, matrix=up)
        return model, first, next(iter(set(model.faces)-before)), world

    def run(pieces):
        model, first, second, world = two()
        moved = [0., 0., 4.]
        found = [outcome(model, first, world(.8, 1.)), outcome(model, first, world(.8, 1.)),
                 outcome(model, second, np.add(world(.8, 1.), moved)), outcome(model, first, world(1.6, 1.))]
        held = model._material_domain_cache[-1][2]
        assert held is model.faces[second if pieces else first]        # what this test is about
        if change == "other tag":
            model.tag(EntityRef("edge", model.faces[first].loop[0].edge), "some tag")
        elif change.startswith("point"):
            face = first if change[-1] == "A" else second
            edge = model.edges[model.faces[face].loop[0].edge]
            position = model.vertices[edge.start].position
            model.move_point(edge.start, *(position+(0., 0., 5e-10)))
        elif change.startswith("radius"):
            _surface_radius(model, first if change[-1] == "A" else second)          # in place: the cache is not cleared
        elif change == "remove B":
            model.remove_face(second)
        elif change == "slot of A on B":
            revision, policy, _, slot = model._material_domain_cache[-1]
            model._material_domain_cache[-1] = revision, policy, model.faces[second if held is model.faces[first] else first], slot
        for face, up in ((first, 0.), (second, 4.)):
            if face not in model.faces:
                continue
            for angle, height in ((.300001, 1.), (.8, .701), (1.2, 1.4), (.9, 1.)):    # near an edge and clear, walked
                model._material_domain_cache.pop(("tree", face), None)
                model._material_domain_cache.pop(("cover", face), None)
                try:
                    found.append(outcome(model, face, np.add(world(angle, height), (0., 0., up))))
                except GeometryError as error:
                    found.append((type(error).__name__, str(error)))
        return found
    branch = run(True)
    with monkeypatch.context() as patch:
        patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
        assert run(False) == branch


def test_the_boxes_of_a_full_turn_face_are_proved_as_by_walks():
    # ``closest_point_normals`` waits for a cover that an answer "inside" has proved: the pieces must not hide it.
    model, face, world = panel()
    for point in (world(2.5, 1.), world(.9, 1.), world(.9, 1.05)):
        model.project_to_face(face, point)
    assert type(base.cover_of(model, face)) is lc.LoopCover and base.cover_of(model, face).proved


def test_an_answer_reaches_the_boxes_in_the_order_of_the_points(monkeypatch):
    """The first point is refused by the walk and served by proved boxes; the second one proves them. Asked together they are
    refused, and the boxes stay unproved, as with walks."""
    quick_edges(monkeypatch)
    states = []
    for kept in (False, True):
        model, face, world, height = base.tilted_tower()
        refused, inside, outside = world(.206902380227652*math.tau, .31*height), world(1.4, .5*height), world(1.4, -.5*height)
        with monkeypatch.context() as patch:
            if kept:
                # The pieces of this extreme face stop at their own limit; let them give the walk's answer to the second point.
                known = feet(model, face, [inside])[0]
                patch.setattr(wt.WalkTree, "holds", lambda self, u, v: True if abs(v-known[1]) < 1e-9 else None)
            else:
                patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
            model.project_to_face(face, outside)
            model.project_to_face(face, outside)
            assert type(base.cover_of(model, face)) is lc.LoopCover and not base.cover_of(model, face).proved
            with pytest.raises(GeometryError) as refusal:
                model.project_to_face_many(face, [refused, inside])
            states.append((str(refusal.value), base.cover_of(model, face).proved))
            model.project_to_face_many(face, [inside, refused])
    assert states[0] == states[1] and not states[0][1]


# ---------------------------------------------------------------- the limits of the walk


@pytest.mark.parametrize("radius, amplitude, length", [(1e-3, 1e5, None), (1., 1e8, 1e-6)])
def test_nothing_is_answered_where_the_walk_stops_at_its_visits(monkeypatch, radius, amplitude, length):
    """Inside by the geometry, but the walk refuses at its limit of visits: so does the call, however often it is asked."""
    model, face, world = base.flat_top_panel(radius, amplitude, length)
    monkeypatch.setattr(lc.CoverUse, "of", classmethod(lambda cls, model, face_id: None))
    outcome(model, face, world(.85, 1.05))
    tree = tree_of(model, face)
    assert type(tree) is wt.WalkTree
    domain = model._material_domain(face)
    refused = 0
    for v in (.2504, .25, .2499, .2496):
        try:
            answer = domain.contains_uv(np.array((.5, v)), model.tolerance.length, boundary=False)
        except GeometryError:
            answer = None
            refused += 1
        assert tree.holds(.5, float(v)) in (None, answer)
        assert tree.holds(.5, float(v)) is None or answer is not None
    assert refused


def test_a_long_tilted_cylinder_is_refused_where_the_walk_refuses(monkeypatch):
    # The point that ``r4_loop_cover`` answers by an accepted difference. The pieces leave it to the walk.
    model, face, world, height = base.tilted_tower()
    monkeypatch.setattr(lc.CoverUse, "of", classmethod(lambda cls, model, face_id: None))
    point = world(.206902380227652*math.tau, .31*height)
    fresh, other = base.tilted_tower()[:2]
    refusal = outcome(fresh, other, point)
    assert "could not be certified" in refusal[1]
    outcome(model, face, world(1.4, .5*height))
    for _ in range(3):
        assert outcome(model, face, point) == refusal
    assert type(tree_of(model, face)) is wt.WalkTree
    for uv in feet(model, face, [point]):
        assert tree_of(model, face).holds(*uv) is None


def test_no_answer_takes_more_visits_than_the_walk_has(monkeypatch, documents):
    """Per answered point: the walk's visits are at most the pieces met here, and those are far below its limits."""
    import dis
    numbers = [step.argval for step in dis.get_instructions(al.AngularLoop._classify) if type(step.argval) is int]
    assert numbers.count(4096) == 2 and 54 in numbers and wt._VISITS <= 4096//4 and wt._DEPTH < 54
    model = from_dict(documents["cone and cylinder"])
    face = cut_faces(model)[0]
    domain = model._material_domain(face)
    tree = wt.WalkTree.of(domain, model.faces[face].surface, model.tolerance.length)
    met = []

    class Todo(list):
        def pop(self):
            met[-1] += 1
            return super().pop()
    monkeypatch.setattr(wt, "list", Todo, raising=False)
    random, answered = np.random.default_rng(4), 0
    for u, v in random.random((60, 2)):
        met.append(0)
        if tree.holds(float(u), float(v)) is None:
            continue
        answered += 1
        with counting_clear() as visits:
            domain.contains_uv(np.array((u, v)), model.tolerance.length, boundary=False)
        assert len(visits) <= 2*met[-1]             # one test a visit, and one a station between two pieces
    assert answered > 40


def counting_clear():
    import contextlib
    import sys

    @contextlib.contextmanager
    def calls():
        found, previous, code = [], sys.getprofile(), al.AngularLoop._clear.__code__
        sys.setprofile(lambda frame, event, arg: found.append(1) if event == "call" and frame.f_code is code else None)
        try:
            yield found
        finally:
            sys.setprofile(previous)
    return calls()


@pytest.mark.parametrize("module, name", [(ep, "_MAX_OPERATIONS"), (al, "_RENEW_OPERATIONS"), (al, "_CLEARANCE_VISITS")])
def test_under_other_work_limits_every_query_is_walked(monkeypatch, documents, module, name):
    model = from_dict(documents["cone and plate"])
    face = cut_faces(model)[0]
    point = model.faces[face].surface.evaluate(.5, .5)
    for _ in range(2):
        outcome(model, face, point)
    assert wt.TreeUse.of(model, face).tree
    monkeypatch.setattr(module, name, getattr(module, name)//2)
    assert wt.TreeUse.of(model, face) is None


def test_an_enclosure_that_takes_too_many_operations_ends_the_loop(monkeypatch, documents):
    # The walk could reach the limit of one engine there: nothing is answered.
    model = from_dict(documents["cone and plate"])
    face = cut_faces(model)[0]
    tree = wt.WalkTree.of(model._material_domain(face), model.faces[face].surface, model.tolerance.length)
    with monkeypatch.context() as patch:
        patch.setattr(al, "_RENEW_OPERATIONS", 20)
        assert tree.holds(.5, .5) is None and tree.loops[0] is False
    fresh = wt.WalkTree(tree.support, tree.bounds, tree.tolerance)
    assert fresh.holds(.5, .5) is not None


@pytest.mark.parametrize("refusal", [ep._BudgetExhausted, GeometryError, FloatingPointError, ZeroDivisionError])
def test_a_station_or_a_closure_the_walk_refuses_at_is_no_answer(monkeypatch, documents, refusal):
    model = from_dict(documents["cone and plate"])
    face = cut_faces(model)[0]
    made = wt.WalkTree.of(model._material_domain(face), model.faces[face].surface, model.tolerance.length)

    def refuse(*args, **kwargs):
        raise refusal("no")
    for owner, name in ((al, "_local_patch"), (al.AngularLoop, "require_closed")):
        tree = wt.WalkTree(made.support, made.bounds, made.tolerance)
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, refuse)
            assert tree.holds(.5, .5) is None


# ---------------------------------------------------------------- a changed model


def _writable(array):
    array.flags.writeable = True
    return array


def _move_vertex(model, face):
    edge = model.edges[model.faces[face].loop[1].edge]
    _writable(model._vertices[edge.start].position)[2] += .125


def _retype_vertex(model, face):
    edge = model.edges[model.faces[face].loop[0].edge]
    model._vertices[edge.start].position.dtype = np.int64


def _surface_radius(model, face):
    object.__setattr__(model.faces[face].surface, "radius", 1.0625)


def _surface_origin(model, face):
    _writable(model.faces[face].surface.origin)[2] += .01


def _surface_side(model, face):
    # The second direction of the chart is stored beside the first two.
    surface = model.faces[face].surface
    object.__setattr__(surface, "_circumferential", -surface._circumferential)


def _surface_swap(model, face):
    record = model._faces[face]
    surface = record.surface
    model._faces[face] = dataclasses.replace(record, surface=dataclasses.replace(surface, height=surface.height*1.25))


def _surface_twin(model, face):
    # An equal support takes over, and then the first one is changed: its pieces must not be extended.
    record = model._faces[face]
    surface = record.surface
    object.__setattr__(record, "surface", dataclasses.replace(surface))
    object.__setattr__(record, "parameterization", None)
    object.__setattr__(surface, "height", surface.height*1.5)


def _curve(model, face):
    return next(model.edges[use.edge].curve for use in model.faces[face].loop if type(model.edges[use.edge].curve) is EllipticArc)


def _arc_sweep(model, face):
    curve = _curve(model, face)
    object.__setattr__(curve, "sweep_angle", curve.sweep_angle*.5)


def _arc_vector(model, face):
    curve = _curve(model, face)
    object.__setattr__(curve, "u_vector", (*curve.u_vector[:2], curve.u_vector[2]*.5))


def _provenance(model, face):
    curve = _curve(model, face)
    object.__setattr__(curve, "reversal_of", dataclasses.replace(curve))


def _direction(model, face):
    record = model._faces[face]
    loop = (OrientedEdge(record.loop[0].edge, not record.loop[0].forward), *record.loop[1:])
    model._faces[face] = dataclasses.replace(record, loop=loop)


def _tolerance(model, face):
    object.__setattr__(model._tolerance, "length", model._tolerance.length*1e4)


def _seam_tag(model, face):
    model._tags.setdefault(EntityRef("edge", model.faces[face].loop[0].edge), set()).add("r4_member_rational_cap")


CHANGES = [_move_vertex, _retype_vertex, _surface_radius, _surface_origin, _surface_side, _surface_swap, _surface_twin, _arc_sweep,
           _arc_vector, _provenance, _direction, _tolerance, _seam_tag]


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("full", [False, True])
def test_a_face_changed_in_place_gets_no_old_answer(monkeypatch, change, full):
    """Direct changes of the stored data, without a transaction and without a new revision."""
    quick_edges(monkeypatch)
    model, face, world = panel() if full else sector()
    model._tolerance = copy.copy(model._tolerance)          # models share the default one
    points = [world(a, z) for a in (.32, .6, .9, 1.35, 1.6) for z in (.6, .75, .9, 1.1, 1.3, 1.4, 1.6)]
    for point in points:
        outcome(model, face, point)
    assert type(tree_of(model, face)) is wt.WalkTree
    held = model._material_domain_cache["tree", face][0]
    revision = model._revision
    change(model, face)
    assert model._revision == revision
    use = wt.TreeUse.of(model, face)
    assert use is None or not use.tree
    assert change is _surface_twin or not wt._same(held, wt.content(model, model.faces[face]))
    expected = walked(monkeypatch, model, face, points)
    for _ in range(3):
        assert [outcome(model, face, point) for point in points] == expected


@pytest.mark.parametrize("field", ["start_angle", "branch", "radius", "origin", "transform"])
def test_an_intersection_curve_changed_in_place_gets_no_old_answer(documents, field):
    model = from_dict(documents["cylinder and cylinder"])
    face = next(f for f in cut_faces(model) if any(
        type(model.edges[use.edge].curve) is CylinderIntersectionCurve for use in model.faces[f].loop))
    for _ in range(2):
        outcome(model, face, model.faces[face].surface.evaluate(.5, .02))
    assert wt.TreeUse.of(model, face).tree
    curve = next(model.edges[use.edge].curve for use in model.faces[face].loop
                 if type(model.edges[use.edge].curve) is CylinderIntersectionCurve)
    owner = curve.second if field in ("radius", "origin") else curve
    old = getattr(owner, field)
    new = {"start_angle": lambda: old+1e-15, "branch": lambda: -old, "radius": lambda: math.nextafter(old, 9.),
           "origin": lambda: (*old[:2], old[2]+1e-9), "transform": lambda: (*old[:2], (0., 0., 1., 1e-9), old[3])}[field]()
    object.__setattr__(owner, field, new)
    assert not wt.TreeUse.of(model, face).tree
    object.__setattr__(owner, field, old)
    assert wt.TreeUse.of(model, face).tree


def arc_notch():
    """A sector of a cylinder between level arcs (stored through points) with a tilted cut in one corner."""
    model = GeometryModel()

    def at(angle, z):
        return model.add_point(math.cos(angle), math.sin(angle), z)
    a, b, c, d, e = at(.2, .2), at(1.4, .2), at(1.4, 1.2), at(.9, 1.8), at(.2, 1.8)
    # The plane z = p x + q y + r through c and d and the point between them.
    k = np.linalg.solve([[math.cos(t), math.sin(t), 1.] for t in (1.4, .9, 1.15)], [1.2, 1.8, 1.5])
    tilted = EllipticArc((0., 0., k[2]), (1., 0., k[0]), (0., 1., k[1]), 1.4, -.5)
    loop = [model.add_arc(a, at(.8, .2), b), model.add_line(b, c), model.add_curve(c, d, tilted),
            model.add_arc(d, at(.5, 1.8), e), model.add_line(e, a)]
    surface = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2., start_angle=0., sweep_angle=1.8)
    return model, model.add_face(loop, surface=surface), loop


def test_every_stored_field_of_every_curve_is_read(documents):
    """Whatever is stored in a curve or its supports: another object there and the kept pieces are not used."""
    met = set()
    for document in documents.values():
        model = from_dict(document)
        for face in cut_faces(model):
            record = model.faces[face]
            held = wt.content(model, record)
            for curve in (model.edges[use.edge].curve for use in record.loop):
                holders = [curve]+[getattr(curve, name) for name in ("first", "second") if hasattr(curve, name)]
                for holder in holders:
                    for field in dataclasses.fields(holder):
                        if (type(curve), type(holder), field.name) in met:
                            continue
                        met.add((type(curve), type(holder), field.name))
                        old = getattr(holder, field.name)
                        support = field.name in ("first", "second")
                        object.__setattr__(holder, field.name, copy.deepcopy(old) if support else object())
                        assert support or not wt._same(wt.content(model, record), held), field.name
                        object.__setattr__(holder, field.name, old)
                        assert wt._same(wt.content(model, record), held)
    assert {EllipticArc, CylinderIntersectionCurve, QuadricIntersectionCurve} <= {kind for kind, *_ in met} and len(met) == 44


def _lost_vertex(model, face):
    model._vertices.pop(model.edges[model.faces[face].loop[1].edge].start)


def _lost_edge(model, face):
    model._edges.pop(model.faces[face].loop[1].edge)


def _no_position(model, face):
    object.__setattr__(model._vertices[model.edges[model.faces[face].loop[1].edge].start], "position", None)


@pytest.mark.parametrize("damage", [_lost_vertex, _lost_edge, _no_position])
def test_damaged_data_is_reported_by_the_walks_own_route(monkeypatch, damage):
    quick_edges(monkeypatch)

    def answer(point):
        try:
            return outcome(model, face, point)
        except Exception as error:
            return type(error).__name__, str(error)
    model, face, world = sector()
    points = [world(.9, 1.), world(1.6, 1.), world(.3, 1.)]
    for point in points:
        outcome(model, face, point)
    assert type(tree_of(model, face)) is wt.WalkTree
    damage(model, face)
    assert wt.content(model, model.faces[face]) is None and wt.TreeUse.of(model, face) is None
    found = [answer(point) for point in points]
    with monkeypatch.context() as patch:
        patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
        assert [answer(point) for point in points] == found


def _start_as_float(model, face):
    edge = model.edges[model.faces[face].loop[1].edge]
    object.__setattr__(edge, "start", float(edge.start))


def _end_as_numpy(model, face):
    edge = model.edges[model.faces[face].loop[0].edge]
    object.__setattr__(edge, "end", np.array(edge.end))


def _edge_as_float(model, face):
    use = model.faces[face].loop[1]
    object.__setattr__(use, "edge", float(use.edge))


def _direction_as_number(model, face):
    use = model.faces[face].loop[1]
    object.__setattr__(use, "forward", int(use.forward))


def _direction_as_array(model, face):
    use = model.faces[face].loop[1]
    if type(use.forward) is np.ndarray:
        use.forward[...] = not use.forward
    else:
        object.__setattr__(use, "forward", np.array(use.forward))


def _other_record_id(model, face):
    edge = model.edges[model.faces[face].loop[1].edge]
    object.__setattr__(edge, "id", 10**6)


def _spline_controls(model, face):
    # The range check reads this name on any curve.
    vars(next(edge.curve for edge in (model.edges[use.edge] for use in model.faces[face].loop)
              if type(edge.curve) is Arc))["control_vertices"] = (999999,)


def _via_as_float(model, face):
    curve = next(edge.curve for edge in (model.edges[use.edge] for use in model.faces[face].loop) if type(edge.curve) is Arc)
    object.__setattr__(curve, "via_vertex", float(curve.via_vertex))


def _extra_on_the_support(model, face):
    vars(model.faces[face].surface)["relative_controls"] = None


def _merge_length(model, face):
    model._tolerance = dataclasses.replace(model._tolerance, area=model._tolerance.area*2)


def _no_tag_set(model, face):
    model._tags[EntityRef("edge", model.faces[face].loop[0].edge)] = None


def _loop_as_array(model, face):
    record = model.faces[face]
    made = np.empty(len(record.loop), dtype=object)
    made[:] = record.loop
    object.__setattr__(record, "loop", made)


def _holes_as_iterator(model, face):
    object.__setattr__(model.faces[face], "holes", iter(model.faces[face].holes))


def _deep_policy(model, face):
    value = ()
    for _ in range(1200):
        value = value,
    model._tolerance = copy.copy(model._tolerance)
    object.__setattr__(model._tolerance, "merge_length", value)


def _policy_as_array(model, face):
    model._tolerance = copy.copy(model._tolerance)
    object.__setattr__(model._tolerance, "merge_length", np.array([1., 2.]))


def _tag_that_is_no_text(model, face):
    model._tags.setdefault(EntityRef("edge", model.faces[face].loop[0].edge), set()).add(7)


def _stamp_as_array(model, face):
    # The stamp of a kept circle, first as an array and then changed in it.
    edge = next(model.edges[use.edge] for use in model.faces[face].loop if type(model.edges[use.edge].curve) is Arc)
    if edge.id in model._arc_cache:
        stamp, frame = model._arc_cache[edge.id]
        if type(stamp) is np.ndarray:
            stamp[0] = 5
        else:
            model._arc_cache[edge.id] = np.array([stamp], dtype=object), frame


def _flipped(model, face):
    use = model.faces[face].loop[0]
    object.__setattr__(use, "forward", not use.forward)


def _circle(model, face):
    edge = next(model.edges[use.edge] for use in model.faces[face].loop if type(model.edges[use.edge].curve) is Arc)
    if edge.id in model._arc_cache:
        _writable(model._arc_cache[edge.id][1].center)[2] += .125


def _notch(cut):
    """Faces of a partial turn: with a tilted cut (main builds its domain at every call), or of level arcs and rulings only
    (main keeps the domain of a later call, and what it then answers after a damage depends on when that was)."""
    model, face, _ = arc_notch() if cut else level_notch()
    surface = model.faces[face].surface
    return model, face, [np.asarray(surface.evaluate(u, v)) for u, v in ((.3, .5), (.75, .5), (.3, .95), (.75, .85), (.3, .11))]


NOTCHED = [_start_as_float, _end_as_numpy, _edge_as_float, _direction_as_number, _direction_as_array, _other_record_id, _spline_controls,
           _via_as_float, _extra_on_the_support, _merge_length, _policy_as_array,
           _tag_that_is_no_text, _no_tag_set, _loop_as_array, _holes_as_iterator, _deep_policy, _stamp_as_array, _flipped, _circle, _lost_vertex, _lost_edge, _no_position]


@pytest.mark.parametrize("damage", NOTCHED)
@pytest.mark.parametrize("cut", [False, True])
def test_a_damage_after_any_number_of_calls_has_the_answers_of_the_route_without_pieces(monkeypatch, cut, damage):
    """The same calls on two equal models, one without the kept pieces: before the damage, after it, and after its repair by an
    edit elsewhere. What other caches of the model hold may depend on the calls before, and must do so alike."""
    quick_edges(monkeypatch)

    def answers(kept, before):
        model, face, points = _notch(cut)
        found = []

        def ask(count):
            for index in range(count):
                try:
                    found.append(outcome(model, face, points[index % len(points)]))
                except Exception as error:
                    found.append((type(error).__name__, str(error)))
        with monkeypatch.context() as patch:
            if not kept:
                patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
            ask(before)
            damage(model, face)
            ask(4)
            damage(model, face) if damage in (_flipped, _circle, _merge_length, _direction_as_array, _stamp_as_array) else None
            ask(3)
        return found
    for before in range(5):
        assert answers(True, before) == answers(False, before), before


def level_notch():
    """A sector with one corner cut out by a level arc and a ruling: arcs through points and rulings only."""
    model = GeometryModel()

    def at(angle, z):
        return model.add_point(math.cos(angle), math.sin(angle), z)
    a, b, c, d, e, f = at(.2, .2), at(1.4, .2), at(1.4, 1.2), at(.9, 1.2), at(.9, 1.8), at(.2, 1.8)
    loop = [model.add_arc(a, at(.8, .2), b), model.add_line(b, c), model.add_arc(c, at(1.1, 1.2), d), model.add_line(d, e),
            model.add_arc(e, at(.5, 1.8), f), model.add_line(f, a)]
    surface = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2., start_angle=0., sweep_angle=1.8)
    return model, model.add_face(loop, surface=surface), loop


def test_reading_the_content_computes_nothing():
    # A circle resolved by the reading would let main keep its domain one call earlier.
    model = cylinder(1., 3., circumferential_segments=6).clone()
    face = sorted(model.faces)[0]
    assert not model._arc_cache
    wt.content(model, model.faces[face])
    assert not model._arc_cache


def test_an_edit_that_keeps_the_ids_and_moves_points(monkeypatch):
    quick_edges(monkeypatch)
    model, face, loop = arc_notch()
    surface = model.faces[face].surface
    points = [np.asarray(surface.evaluate(u, v)) for u in (.2, .5, .75) for v in (.05, .09, .12, .3, .7, .85)]
    found = []
    for level in (.2, .3, .15):                     # of the lower arc: its two ends and the point it runs through
        with model.transaction():
            for vertex in (model.edges[loop[0]].start, model.edges[loop[0]].curve.via_vertex, model.edges[loop[0]].end):
                x, y, _ = map(float, model.vertices[vertex].position)
                model.move_point(vertex, x, y, level)
            model.set_face_surface(face, surface)
        assert tree_of(model, face) is None and [use.edge for use in model.faces[face].loop] == loop
        found.append(walked(monkeypatch, model, face, points))
        for _ in range(2):
            assert [outcome(model, face, point) for point in points] == found[-1]
        assert type(tree_of(model, face)) is wt.WalkTree
    assert found[0] != found[1] != found[2] != found[0]
    # The cached circle of an arc is public: its arrays can change under a kept face.
    frame = model.arc_frame(loop[0])
    assert wt.TreeUse.of(model, face).tree
    _writable(frame.center)[2] += .125
    assert not wt.TreeUse.of(model, face).tree


def test_edits_and_rolled_back_edits_leave_no_pieces():
    model, face, world = sector()
    point = world(.9, 1.)
    before = [outcome(model, face, point) for _ in range(3)][0]
    with pytest.raises(RuntimeError):
        with model.transaction():
            assert wt.TreeUse.of(model, face) is None
            model.add_point(9., 9., 9.)
            assert outcome(model, face, point) == before and tree_of(model, face) is None
            raise RuntimeError("roll back")
    assert tree_of(model, face) is None
    with counting() as walks:
        assert [outcome(model, face, point) for _ in range(3)] == [before]*3
    assert len(walks) == 1


def _whole(model):
    """Whether every entry of the private cache is one that its owner writes in one step: nothing half made is left there."""
    for key, entry in model._material_domain_cache.items():
        if type(key) is int:
            assert type(entry) is tuple and len(entry) == (4 if key == -1 else 3)
            assert key == -1 or entry[1] is model._faces[key] and entry[2].support is entry[1].surface
        elif key[0] == "tree":
            assert len(entry) == 4 and entry[2] is model._faces[key[1]]
            assert entry[1] is False or wt._same(entry[0], wt.content(model, entry[2]))
        else:
            assert key[0] == "cover" and len(entry) == 2        # no token of a build that has ended
    return True


@pytest.mark.parametrize("make", ["cut", "level", "full"])
def test_the_library_leaves_its_private_cache_whole(monkeypatch, make):
    """Edits, a rollback, a change hook and a walk that fail halfway, copies, restores and save/load: the cache holds nothing
    after them that was damaged or half made, and the answers are those of the route without pieces."""
    quick_edges(monkeypatch)
    model, face, *_ = panel() if make == "full" else arc_notch() if make == "cut" else level_notch()
    surface = model.faces[face].surface
    points = scatter(model, face, np.random.default_rng(12), 12)

    def ask(model, count=3):
        for _ in range(count):
            found = [outcome(model, face, point) for point in points]
        return found
    before = ask(model)
    assert _whole(model) and model._material_domain_cache
    twin = model.clone(preserve_identity=True)
    assert not twin._material_domain_cache and ask(twin) == before and _whole(twin)
    loaded = from_dict(json.loads(json.dumps(to_dict(model))))
    assert not loaded._material_domain_cache and ask(loaded) == walked(monkeypatch, loaded, face, points) and _whole(loaded)
    snapshot = model.topology_snapshot()

    def failing(*_args, **_kwargs):
        ask(model, 1)
        raise RuntimeError("halfway")
    # An edit that is rolled back, also after queries inside it.
    with pytest.raises(RuntimeError):
        with model.transaction():
            model.add_point(9., 9., 9.)
            failing()
    assert _whole(model) and ask(model) == before
    # A hook that asks and then fails.
    model._change_hooks.append(failing)
    try:
        model.add_point(8., 8., 8.)
    except Exception:
        pass
    model._change_hooks.remove(failing)
    assert _whole(model) and ask(model) == before
    # A walk, a build and a refinement that are interrupted.
    for owner, name in ((al.AngularLoop, "_classify"), (al.AngularLoop, "bind"), (al, "_local_patch")):
        model._material_domain_cache.clear()
        for asked in range(3):
            with monkeypatch.context() as patch:
                def interrupted(*_args, **_kwargs):
                    raise KeyboardInterrupt
                patch.setattr(owner, name, interrupted)
                try:
                    model.project_to_face(face, points[asked])
                except KeyboardInterrupt:
                    pass
            assert _whole(model)
            assert [outcome(model, face, point) for point in points[:asked+1]] == before[:asked+1]
    model.restore_topology(snapshot)
    assert model.faces[face].surface is not None and ask(model) == before and _whole(model)
    assert surface is not None


def test_only_the_owners_write_to_the_private_cache():
    """No other module names it but the planner, which gives its own view of a model an empty one."""
    source = Path(wt.__file__).resolve().parent
    named = {path.relative_to(source).as_posix() for path in source.rglob("*.py")
             if "_material_domain_cache" in path.read_text(encoding="utf-8")}
    assert named == {"model.py", "r4_loop_cover.py", "r4_walk_tree.py", "_planning_model_state.py", "_planning_stages.py"}


def test_copies_are_their_own_and_nothing_keeps_a_model_alive(monkeypatch):
    model, face, world = sector()
    points = [world(a, z) for a in (.6, .9, 1.6) for z in (.6, 1., 1.5)]
    expected = [outcome(model, face, point) for point in points]
    tree = tree_of(model, face)
    twin = model.clone(preserve_identity=True)
    assert tree_of(twin, face) is None
    assert [outcome(twin, face, point) for point in points] == expected and tree_of(twin, face) is not tree
    try:
        others = [copy.deepcopy(model), pickle.loads(pickle.dumps(model))]
    except (TypeError, GeometryError):
        others = []                                 # a model that cannot be copied this way has no copy to answer wrongly
    for other in others:
        assert tree_of(other, face) is not tree
        _surface_radius(other, face)
        assert [outcome(other, face, point) for point in points] != expected
        assert [outcome(other, face, point) for point in points] == walked(monkeypatch, other, face, points)
    assert [outcome(model, face, point) for point in points] == expected
    gone = weakref.ref(model)
    del model, others
    gc.collect()
    assert gone() is None and tree.holds(.5, .5) is not None


def test_pieces_are_shared_by_threads(monkeypatch, documents):
    model = from_dict(documents["cone and plate"])
    face = cut_faces(model)[0]
    points = scatter(model, face, np.random.default_rng(9), 40)
    quick_edges(monkeypatch)
    expected = walked(monkeypatch, model, face, points)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda point: outcome(model, face, point), points)) == expected


# ---------------------------------------------------------------- bounds and scope


def test_the_pieces_of_a_face_and_of_a_model_are_bounded(monkeypatch, documents):
    quick_edges(monkeypatch)
    monkeypatch.setattr(wt, "_PIECES", 60)
    monkeypatch.setattr(wt, "_TOTAL", 150)
    model = from_dict(documents["cone and plate"])
    faces, random = cut_faces(model), np.random.default_rng(0)
    assert len(faces) >= 4
    for face in faces:
        points = scatter(model, face, random, 16)
        expected = walked(monkeypatch, model, face, points)
        assert [outcome(model, face, point) for point in points] == expected
        assert tree_of(model, face).count <= 61
        assert sum(entry[1].count for key, entry in model._material_domain_cache.items()
                   if type(key) is tuple and key[0] == "tree" and entry[1]) <= 150
    assert sum(type(tree_of(model, face)) is wt.WalkTree for face in faces) < len(faces)


def test_the_whole_pieces_of_many_loops_count_as_well(monkeypatch):
    quick_edges(monkeypatch)
    model, face, world = sector()
    with_hole(model, face)
    record = model.faces[face]
    model._faces[face] = dataclasses.replace(record, holes=record.holes*256)
    points = [world(.47, 1.), world(1.3, 1.)]
    expected = [outcome(model, face, point) for point in points]
    assert tree_of(model, face) is False                    # 2056 whole spans and connectors
    assert [outcome(model, face, point) for point in points] == expected
    # The bound holds for all trees, also those that have not answered yet.
    monkeypatch.setattr(wt, "_TOTAL", 40)
    kept = [sector() for _ in range(2)]
    assert all(outcome(model, face, world(.9, 1.)) for model, face, world in kept)
    model, face, _ = kept[0]
    tree = tree_of(model, face)
    assert tree.count == 2*len(model.faces[face].loop) and not tree.loops


def test_threads_count_only_the_pieces_that_are_kept(monkeypatch):
    import sys
    quick_edges(monkeypatch)
    model, face, world = sector(pieces=(9, 9))
    outcome(model, face, world(.9, 1.))
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    try:
        with ThreadPoolExecutor(6) as pool:
            assert len(set(pool.map(lambda _: outcome(model, face, world(.9, 1.)), range(6)))) == 1
            list(pool.map(lambda index: outcome(model, face, world(.31+.01*(index % 3), 1.)), range(18)))
    finally:
        sys.setswitchinterval(interval)
    tree = tree_of(model, face)

    def held(piece):
        return 1+sum(map(held, piece.halves or ()))
    assert tree.count == sum(map(held, tree.loops[0]))


class _Foreign:
    """Any use of it is recorded: the reading of the key must not run code of an unknown object."""
    used = []

    def __getattr__(self, name):
        self.used.append(name)
        raise AttributeError(name)

    def _use(self, *_args):
        self.used.append("called")
        raise RuntimeError("foreign code")
    __eq__ = __lt__ = __iter__ = __len__ = __bool__ = __float__ = __index__ = __hash__ = __getitem__ = _use


def _subclassed(old):
    """An equal object of a subclass."""
    kind = type("Other", (type(old),), {})
    if isinstance(old, np.ndarray):
        return old.view(kind)
    if dataclasses.is_dataclass(old):
        made = object.__new__(kind)
        for name in (field.name for field in dataclasses.fields(old)):
            object.__setattr__(made, name, getattr(old, name))
        for name in vars(old) if hasattr(old, "__dict__") else ():
            object.__setattr__(made, name, vars(old)[name])
        return made
    return kind(old)


def _nested(old):
    value = ()
    for _ in range(1200):
        value = value,
    return value


# What is put in the place of a stored value. None of them: the value has no such twin.
WRONG = {
    "None": lambda old: None if old is not None else 0,
    "list": lambda old: list(old) if isinstance(old, (tuple, set, dict, np.ndarray)) else [old],
    "array": lambda old: np.array(old, dtype=object),
    "iterator": lambda old: iter(old) if isinstance(old, (tuple, set, dict, np.ndarray)) else iter((old,)),
    "text": str,
    "float": lambda old: float(old) if isinstance(old, (int, float)) else 1.5,
    "numpy number": lambda old: (np.int64 if type(old) is int else np.float64)(old) if type(old) in (int, float) else np.float64(1),
    "bool": lambda old: bool(old),
    "whole": lambda old: int(old) if isinstance(old, (int, float)) and math.isfinite(old) else 1,
    "nan": lambda old: (math.nan,)*3 if isinstance(old, (tuple, np.ndarray)) else math.nan,
    "minus zero": lambda old: -0. if isinstance(old, float) else (-0.,)*3,
    "subclass": lambda old: _subclassed(old) if type(old) is not bool and old is not None else 1,
    "nested": _nested,
    "foreign": lambda old: _Foreign(),
}


def _put(holder, name, value):
    if type(holder) is dict:
        holder[name] = value
    else:
        object.__setattr__(holder, name, value)


#: What a model holds that a key reads: the public views beside the stores that they show.
STORES = ("_tolerance", "_edges", "edges", "_vertices", "vertices", "_faces", "faces", "_tags", "_arc_cache")


def _rows(model, face):
    """``{"class.attribute": (holder, attribute)}`` of everything a key on the face reads."""
    record, rows = model.faces[face], {}

    def add(holder, names, title=None):
        for name in names:
            rows.setdefault(f"{title or type(holder).__name__}.{name}", (holder, name))
    add(model, STORES)
    add(record, ("surface", "parameterization", "loop", "holes"))
    for holder in (model._tolerance, record.surface):
        add(holder, [name for name in vars(holder)] if hasattr(holder, "__dict__") else
            [field.name for field in dataclasses.fields(holder)])
    for use in record.loop:
        edge = model.edges[use.edge]
        curve = edge.curve
        add(use, ("edge", "forward"))
        add(edge, ("id", "start", "end", "curve"))
        add(model._vertices[edge.start], ("id", "position"))
        for holder in (curve, getattr(curve, "first", None), getattr(curve, "second", None)):
            if holder is not None:
                add(holder, [field.name for field in dataclasses.fields(holder)])
        if type(curve) is Arc and edge.id in model._arc_cache:
            add(model._arc_cache, (edge.id,), "circles")
            add(model._arc_cache[edge.id][1], ("radius", "sweep", "center", "e1", "e2", "normal"))
        reference = EntityRef("edge", use.edge)
        if reference in model._tags:
            rows.setdefault("tags.edge", (model._tags, reference))
    return rows


def _faces_of_every_kind(documents):
    model, face, points = _notch(True)
    model._tags[EntityRef("edge", model.faces[face].loop[2].edge)] = {"some tag"}
    yield model, face, points[:1]
    for name in ("cylinder and cylinder", "cone and cylinder"):
        model = from_dict(documents[name])
        kinds = CylinderIntersectionCurve, QuadricIntersectionCurve
        face = next(f for f in cut_faces(model) if type(model.faces[f].surface) is (Cone if name[:4] == "cone" else Cylinder) and any(
            type(model.edges[use.edge].curve) in kinds for use in model.faces[f].loop))
        yield model, face, [model.faces[face].surface.evaluate(.5, .5)]


def test_every_attribute_that_is_read_has_a_row(documents):
    """The rows of the table below are what the source reads: an attribute added there without a row fails here."""
    import ast
    import inspect
    import textwrap
    rows = {key for model, face, _ in _faces_of_every_kind(documents) for key in (
        outcome(model, face, model.faces[face].surface.evaluate(.5, .5)) and _rows(model, face))}
    tables = {Cylinder: wt._CYLINDER, Cone: wt._CONE, EllipticArc: wt._ELLIPSE, CylinderIntersectionCurve: wt._CROSSING,
              wt._CylinderSupport: wt._CROSSED, QuadricIntersectionCurve: wt._QUADRIC, wt.RuledSupport: wt._RULED,
              wt.QuadricSupport: wt._CONIC, wt.TolerancePolicy: wt._POLICY}
    apart = {"first", "second", "reversal_of"}          # read one by one in ``_Content.curve``
    for kind, table in tables.items():
        names = {name for name, _ in table} | (set(wt._VECTORS) if kind in (Cylinder, Cone) else set())
        stored = {field.name for field in dataclasses.fields(kind)} | ({"_circumferential"} if kind in (Cylinder, Cone) else set())
        assert names == stored-apart, kind
        assert {f"{kind.__name__}.{name}" for name in stored} <= rows, kind
    read = set()
    for function in (wt._content, wt._circle, wt._Content.curve):
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        read |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        read |= {node.args[1].value for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and getattr(node.func, "id", "") == "getattr" and isinstance(node.args[1], ast.Constant)}
    read |= {"faces", "_faces"}                         # ``TreeUse.of``
    own = {"tolerance", "take", "read", "curve", "circles", "bits", "append", "get", "cut", "pack"}
    assert read-own <= {key.split(".")[1] for key in rows}, read-own-{key.split(".")[1] for key in rows}
    assert wt._LONGEST == 4 and wt._REVERSALS == 4


@pytest.mark.parametrize("wrong", WRONG)
def test_a_value_of_another_type_or_only_equal_goes_to_the_walks_own_route(monkeypatch, documents, wrong):
    """Every stored value a key reads, replaced: the kept pieces are not used, no code of the new value runs, and the answer
    or the error, type and text, is that of the route without pieces."""
    import re
    quick_edges(monkeypatch)
    count = 0
    for model, face, points in _faces_of_every_kind(documents):
        def ask():
            try:
                return [outcome(model, face, point) for point in points]
            except Exception as error:
                return type(error).__name__, re.sub("0x[0-9A-Fa-f]+", "", str(error))
        whole = [ask(), ask()][0]
        held, record = tree_of(model, face), model.faces[face]
        assert type(held) is wt.WalkTree
        for key, (holder, name) in _rows(model, face).items():
            old = holder[name] if type(holder) is dict else getattr(holder, name)
            circles, entry = dict(model._arc_cache), dict(model._material_domain_cache)
            try:
                if WRONG[wrong](old) is old:            # nothing would be replaced
                    continue
            except (TypeError, ValueError):
                continue
            found = []
            for kept in (True, False):
                _put(holder, name, WRONG[wrong](old))
                del _Foreign.used[:]
                # The store and the view of the faces are asked one step before the key.
                key_now = wt.TreeUse.of(model, face) if name in ("faces", "_faces") else wt.content(model, record)
                assert not _Foreign.used and not wt._same(key_now, model._material_domain_cache["tree", face][0]), key
                with monkeypatch.context() as patch:
                    if not kept:
                        patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
                    found.append(ask())
                _put(holder, name, old)
                for store, saved in ((model._arc_cache, circles), (model._material_domain_cache, entry)):
                    store.clear()
                    store.update(saved)
                count += 1
            assert found[0] == found[1], key
        assert ask() == whole and tree_of(model, face) is held
    assert count > (20 if wrong in ("text", "float", "bool", "whole") else 100)


def _reads(model, call):
    """The names of the attributes of the model that the call reads, methods and class properties aside."""
    kind, names = type(model), set()

    def reading(self, name):
        names.add(name)
        return object.__getattribute__(self, name)
    kind.__getattribute__ = reading
    try:
        call()
    finally:
        del kind.__getattribute__
    return {name for name in names if name in vars(model)}


def test_the_key_reads_every_attribute_that_the_walks_own_route_reads(monkeypatch, documents):
    """Recorded on the model itself: what the route without pieces reads, the public views included, is what the key reads,
    but for the state that ``walks_plainly`` asks and the private cache itself."""
    quick_edges(monkeypatch)
    main, key = set(), set()
    for model, face, points in _faces_of_every_kind(documents):
        with monkeypatch.context() as patch:
            patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
            main |= _reads(model, lambda: [outcome(model, face, point) for point in points])
        outcome(model, face, points[0])
        reads = _reads(model, lambda: wt.TreeUse.of(model, face))
        assert {"edges", "vertices", "faces", "_edges", "_vertices", "_faces", "_tolerance", "_tags", "_arc_cache"} <= reads
        key |= reads
    assert main-key <= {"_revision"}                    # only ``_material_domain``'s own key: it clears no answer
    assert main-{"_revision", "_transaction_journal", "_notifying_hooks", "_material_domain_cache"} <= set(STORES)


@pytest.mark.parametrize("name", ["edges", "vertices", "faces"])
@pytest.mark.parametrize("make", ["empty", "less", "other record", "plain dictionary", "foreign"])
@pytest.mark.parametrize("kind", ["sector", "arcs", "full"])
def test_another_public_view_is_what_the_walks_own_route_reads(monkeypatch, name, make, kind):
    """``edges``, ``vertices`` and ``faces`` are plain attributes and the ones main's route reads: a kept tree of what the
    private stores hold must not answer for another view."""
    from collections import UserDict
    from types import MappingProxyType
    quick_edges(monkeypatch)
    model, face, *_ = sector() if kind == "sector" else _notch(True) if kind == "arcs" else panel()
    points = [model.faces[face].surface.evaluate(*q) for q in ((.5, .5), (.02, .97))]

    def ask():
        found = []
        for point in points:
            for call in (lambda: outcome(model, face, point), lambda: model.project_to_face_many(face, [point])):
                try:
                    found.append(repr(call()))
                except Exception as error:
                    found.append((type(error).__name__, str(error)))
        return found
    whole = [ask(), ask(), ask()][0]
    store, view = getattr(model, "_"+name), getattr(model, name)
    use = model.faces[face].loop[0]
    chosen = {"edges": use.edge, "vertices": model.edges[use.edge].start, "faces": face}[name]
    other = dict(store)
    if make == "less":
        del other[chosen]
    elif make == "other record":
        record = store[chosen]
        other[chosen] = dataclasses.replace(record, **(
            dict(position=record.position*1.5) if name == "vertices" else dict(start=record.end, end=record.start)
            if name == "edges" else dict(loop=record.loop[::-1])))
    shown = {"empty": lambda: MappingProxyType({}), "plain dictionary": lambda: other,
             "foreign": lambda: MappingProxyType(UserDict(other))}.get(make, lambda: MappingProxyType(other))()
    setattr(model, name, shown)
    found = [ask(), ask()]
    with monkeypatch.context() as patch:
        patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
        assert found == [ask()]*2
    setattr(model, name, view)
    assert ask() == whole


def test_no_stand_in_for_a_model_reaches_the_pieces(monkeypatch, documents):
    """The pieces are asked by a method of ``GeometryModel`` for a model of exactly that type. A stand-in that sets a public
    ``edges`` of its own and hands the rest on (as in ``same_support_material_relation``) hands on the bound method of its
    source: the source is asked. Called with the stand-in itself, or with a subclass, every query is walked."""
    import ast
    quick_edges(monkeypatch)
    source = Path(wt.__file__).resolve().parent
    callers = {}
    for path in source.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "TreeUse" in text or "_project_builtin_face_many" in text:
            callers[path.name] = sum(isinstance(node, ast.Attribute) and node.attr == "_project_builtin_face_many"
                                     and not (isinstance(node.value, ast.Name) and node.value.id == "self")
                                     for node in ast.walk(ast.parse(text)))
    assert callers == {"model.py": 0, "r4_walk_tree.py": 0}
    model, face, *_ = sector()
    point = model.faces[face].surface.evaluate(.5, .5)
    whole = [outcome(model, face, point) for _ in range(3)][0]

    class ProofView:
        def __init__(self, source, face_id):
            self.source, self.faces = source, {face_id: source.faces[face_id]}
            self.edges = {}

        def __getattr__(self, name):
            return getattr(self.source, name)
    view, asked = ProofView(model, face), []
    of = wt.TreeUse.of.__func__
    monkeypatch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: asked.append((model, use := of(
        cls, model, face_id))) or use))
    assert outcome(view, face, point) == whole and asked[-1][0] is model and asked[-1][1].tree
    # The method run on the stand-in itself: the walk's own route.
    GeometryModel._project_builtin_face_many(view, face, model.faces[face].surface, np.array([point]), None)
    assert asked[-1] == (view, None)


def test_the_planners_view_of_a_model_answers_as_the_walk(monkeypatch):
    """The planner's disposable view is a ``GeometryModel`` with new faces over the stores of its source."""
    from anygeometry._planning_stages import WorkerModel
    quick_edges(monkeypatch)
    model, face, *_ = sector()
    points = scatter(model, face, np.random.default_rng(3), 6)
    worker = object.__new__(WorkerModel)
    worker.model, worker.pid = model, os.getpid()
    view = worker.view((face,))
    found = [outcome(view, face, point) for point in points*3]
    assert type(tree_of(view, face)) is wt.WalkTree and view._faces is not model._faces
    assert found == walked(monkeypatch, view, face, points*3)


def test_a_loop_whose_whole_spans_pass_the_visit_limit_is_not_kept(monkeypatch):
    """Every query visits every whole span and connector: beyond the limit no answer can come from the pieces."""
    quick_edges(monkeypatch)
    for pieces, kept in (((255, 255), True), ((256, 255), False)):
        model, face, *_ = sector(pieces=pieces)
        spans = len(model.faces[face].loop)
        assert (2*spans <= wt._VISITS) is kept
        point = model.faces[face].surface.evaluate(.5, .5)
        found = [outcome(model, face, point) for _ in range(2)]
        assert found[0] == found[1] and bool(tree_of(model, face)) is kept


def test_threads_do_not_pass_the_limit_of_a_face_together(monkeypatch):
    """Two threads that both see room for two more pieces before either has added them."""
    import threading
    model, face, *_ = sector()
    surface = model.faces[face].surface
    tree = wt.WalkTree.of(model._material_domain(face), surface, model.tolerance.length)
    roots = tree._roots(tree.bounds[0])
    monkeypatch.setattr(wt, "_PIECES", tree.count+2)
    gate, halved = threading.Barrier(2, timeout=20), wt.WalkTree._halved

    def both(self, piece):
        made = halved(self, piece)                      # each has formed its halves before either is counted
        gate.wait()
        return made
    monkeypatch.setattr(wt.WalkTree, "_halved", both)
    curved = [piece for piece in roots if piece.span is not None][:2]
    kept = []
    threads = [threading.Thread(target=lambda piece=piece: kept.append(tree._parted(piece))) for piece in curved]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert tree.count == wt._PIECES and len(kept) == 2 and kept.count(None) == 1


def test_a_hole_list_that_can_be_read_once_is_left_to_the_walk(monkeypatch):
    quick_edges(monkeypatch)
    for many in (False, True):
        found = []
        for kept in (True, False):
            model, face, world = sector(sweep=2., start=0.)
            with_hole(model, face)
            with monkeypatch.context() as patch:
                if not kept:
                    patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
                outcome(model, face, world(.55, .85))
                outcome(model, face, world(.55, .85))
                _holes_as_iterator(model, face)
                try:
                    if many:
                        found.append([part.tobytes() for part in model.project_to_face_many(
                            face, [world(.85, 1.), world(.55, .85)])])
                    else:
                        found.append(outcome(model, face, world(.85, 1.)))
                except Exception as error:
                    found.append((type(error).__name__, str(error)))
        assert found[0] == found[1]


def test_a_kept_stamp_that_can_change_in_place_is_no_key(monkeypatch):
    quick_edges(monkeypatch)
    found = []
    for kept in (True, False):
        model, face, points = _notch(True)
        with monkeypatch.context() as patch:
            if not kept:
                patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
            answers = []
            model.arc_frame(next(use.edge for use in model.faces[face].loop if type(model.edges[use.edge].curve) is Arc))
            for step in (lambda: _stamp_as_array(model, face), lambda: _stamp_as_array(model, face),
                         lambda: _circle(model, face)):
                step()
                answers += [outcome(model, face, points[0]), outcome(model, face, points[0])]
        found.append(answers)
    assert found[0] == found[1] and "refused" in found[0][-1][1]


def test_two_threads_that_form_the_same_roots_keep_one_set(monkeypatch):
    from threading import Barrier
    quick_edges(monkeypatch)
    model, face, world = sector()
    outcome(model, face, world(.9, 1.))
    barrier, roots = Barrier(2, timeout=60), wt.WalkTree._roots

    def together(self, bound):
        made = roots(self, bound)
        barrier.wait()
        return made
    monkeypatch.setattr(wt.WalkTree, "_roots", together)
    with ThreadPoolExecutor(2) as pool:
        assert len(set(pool.map(lambda _: outcome(model, face, world(.8, .66)), range(2)))) == 1
    tree = tree_of(model, face)

    def held(piece):
        return 1+sum(map(held, piece.halves or ()))
    assert tree.count == sum(map(held, tree.loops[0])) > tree.whole


@pytest.mark.parametrize("name", list(base.SHAPES))
def test_the_route_with_boxes_is_the_same_with_and_without_the_pieces(monkeypatch, name):
    """Full turns, where the boxes of ``r4_loop_cover`` answer too: the same calls in the same order on two equal models."""
    quick_edges(monkeypatch)
    found = []
    for kept in (True, False):
        model, face, _ = panel(**base.SHAPES[name])
        points = scatter(model, face, np.random.default_rng(8), 40)
        with monkeypatch.context() as patch:
            if not kept:
                patch.setattr(wt.TreeUse, "of", classmethod(lambda cls, model, face_id: None))
            found.append([(outcome(model, face, point), getattr(base.cover_of(model, face), "proved", None)) for point in points])
    assert found[0] == found[1]


def test_contexts_hooks_and_error_settings_send_every_query_to_the_walk(documents):
    from anygeometry.r4_trim_membership import experimental_trim_membership
    model, face, world = sector()
    for _ in range(3):
        model.project_to_face(face, world(.9, 1.))
    assert wt.TreeUse.of(model, face).tree
    with experimental_trim_membership():
        assert wt.TreeUse.of(model, face) is None
    with np.errstate(under="raise"):
        assert wt.TreeUse.of(model, face) is None
    seen = []
    model.add_change_hook(lambda *args: seen.append(wt.TreeUse.of(model, face))) if hasattr(model, "add_change_hook") else None
    model.add_point(5., 5., 5.)
    assert all(found is None for found in seen)
    model.__class__ = type("Other", (type(model),), {})
    assert wt.TreeUse.of(model, face) is None


def test_points_off_the_chart_and_numbers_without_order_are_left_to_the_walk():
    model, face, _ = sector()
    tree = wt.WalkTree.of(model._material_domain(face), model.faces[face].surface, model.tolerance.length)
    for uv in ((math.nan, .5), (.5, math.nan), (-1e-300, .5), (.5, 1.0000000000000002), (math.inf, .5)):
        assert tree.holds(*uv) is None


def test_every_piece_holds_its_curve_and_the_band(documents):
    """The published points of a kept piece, moved by the tolerance along either chart direction, are inside its bounds."""
    for name in ("cylinder and cylinder", "cone and cylinder"):
        model = from_dict(documents[name])
        for face in cut_faces(model, 3):
            record, surface = model.faces[face], model.faces[face].surface
            tree = wt.WalkTree.of(model._material_domain(face), surface, model.tolerance.length)
            for u, v in np.random.default_rng(6).random((12, 2)):
                tree.holds(float(u), float(v))
            for root, use in zip(tree.loops[0], record.loop):
                todo = [root]
                while todo:
                    piece = todo.pop()
                    if piece.halves:
                        assert piece.halves[0].last is piece.halves[1].first
                        todo += piece.halves
                        continue
                    (left, right), = piece.sides
                    assert piece.low <= min(piece.first.height, piece.last.height)
                    assert max(piece.first.height, piece.last.height) <= piece.high
                    t = np.linspace(float(piece.lower), float(piece.upper), 5)
                    for point in model.sample_edge(use.edge, t if use.forward else 1-t):
                        u, v = surface.local_uv(point)
                        band = .99*tree.tolerance
                        least = min(surface.radius_start, surface.radius_end) if type(surface) is Cone else surface.radius
                        for du, dv in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                            du, dv = du*band/(max(least, .1)*2*abs(surface.sweep_angle)), dv*band/surface.height
                            assert left <= u+du <= right and piece.low <= v+dv <= piece.high


def test_the_parallel_planner_admits_the_module_in_its_workers():
    # A stored state that its ledger does not know would make every later plan of the process a serial one.
    try:
        from tests import test_planning_special_route_modules as special
    except ImportError:
        import test_planning_special_route_modules as special
    assert special.fresh(special.WORKER_LEDGER, "r4_loop_cover r4_walk_tree") == []
