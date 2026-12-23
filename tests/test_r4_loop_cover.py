"""Points well inside a trimmed full-turn cylinder face are answered from kept boundary boxes (``r4_loop_cover``).

The reference is always the exact walk: the same query on the same model with the cover set aside. Every compared answer is
bit for bit (point, uv, distance), refusals included.
"""

import contextlib
import dataclasses
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel
from anygeometry import exact_predicates as ep
from anygeometry import r4_angular_loop as al
from anygeometry import r4_loop_cover as lc
from anygeometry.exact_curves import EllipticArc
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.runtime_diagnostics import collect_runtime_diagnostics
from anygeometry.surfaces import Cylinder

try:
    from tests import test_r4_elliptic_domain_reuse as base
except ImportError:
    import test_r4_elliptic_domain_reuse as base

native_classes = base.native_classes


def _frame(tilt):
    """An orthonormal frame (x, y, axis), tilted off the world axes."""
    axis = np.array((math.sin(tilt)*.6, math.sin(tilt)*.8, math.cos(tilt)))
    x = np.cross((0., 1., 0.), axis)
    x /= np.linalg.norm(x)
    return x, np.cross(axis, x), axis


def panel(first=.3, last=1.4, radius=1., height=2., slopes=(.2, -.2), pieces=(1, 1), tilt=0., origin=(0., 0., 0.),
          start=0., sweep=math.tau, reverse=False, levels=(.5, 1.5)):
    """A panel of a full-turn cylinder between two rulings and two chains of tilted elliptic arcs."""
    x, y, axis = _frame(tilt) if tilt else np.eye(3)
    origin = np.asarray(origin)
    model = GeometryModel()

    def chain(level, slope, count):
        angles = np.linspace(first, last, count+1)
        arcs = [EllipticArc(tuple(origin+level*axis), tuple(radius*x+slope*axis), tuple(radius*y), float(a), float(b-a))
                for a, b in zip(angles, angles[1:])]
        ids = [model.add_point(*map(float, arcs[0].evaluate(np.asarray((0.,)))[0]))]
        edges = []
        for arc in arcs:
            ids.append(model.add_point(*map(float, arc.evaluate(np.asarray((1.,)))[0])))
            edges.append(model.add_curve(ids[-2], ids[-1], arc))
        return ids, edges
    low, low_edges = chain(levels[0], slopes[0], pieces[0])
    high, high_edges = chain(levels[1], slopes[1], pieces[1])
    right, left = model.add_line(low[-1], high[-1]), model.add_line(high[0], low[0])

    def support(angle, sweep):
        turned = math.cos(angle)*x+math.sin(angle)*y
        return Cylinder(tuple(origin), tuple(axis), tuple(turned), radius, height, sweep_angle=sweep)
    loop = [*low_edges, right, *high_edges, left]
    # A new face may not cross the seam of its chart, so it is committed with the seam on the far side; the chart under
    # test (its seam at ``start``, possibly inside the face) is put in place afterwards.
    face = model.add_face(loop[::-1] if reverse else loop, surface=support((first+last)/2-math.pi, math.tau))
    model._faces[face] = dataclasses.replace(model._faces[face], surface=support(start, sweep))

    def world(angle, level, scale=1.):
        return origin+scale*radius*(math.cos(angle)*x+math.sin(angle)*y)+level*axis
    return model, face, world


def outcome(model, face, point):
    try:
        found = model.project_to_face(face, point)
    except (GeometryError, ArithmeticError) as error:
        return type(error).__name__, str(error)
    return np.asarray(found[0]).tobytes(), np.asarray(found[1], dtype=float).tobytes(), float(found[2]).hex()


def walked(monkeypatch, model, face, points):
    """The outcomes of the exact walk."""
    with monkeypatch.context() as patch:
        patch.setattr(lc.CoverUse, "of", classmethod(lambda cls, model, face_id: None))
        return [outcome(model, face, point) for point in points]


@contextlib.contextmanager
def counting():
    """The exact walks made inside, as a growing list (seen by a profile hook: no helper is replaced)."""
    calls, previous, code = [], sys.getprofile(), al.AngularLoop._classify.__code__

    def hook(frame, event, arg):
        if event == "call" and frame.f_code is code:
            calls.append(1)
    sys.setprofile(hook)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


def cover_of(model, face):
    held = model._material_domain_cache.get(("cover", face))
    return None if held is None else held[1]


def warm(model, face, point):
    model.project_to_face(face, point)
    model.project_to_face(face, point)
    assert type(cover_of(model, face)) is lc.LoopCover
    return cover_of(model, face)


SHAPES = {
    "plain": dict(),
    "two and one arcs": dict(pieces=(2, 1)),
    "two and two arcs": dict(pieces=(2, 2)),
    "level arcs": dict(slopes=(0., 0.)),
    "steep arcs": dict(slopes=(.45, .45), radius=1., height=2.),
    "negative sweep": dict(sweep=-math.tau),
    "reversed loop": dict(reverse=True),
    "tilted": dict(tilt=.7),
    "tilted, negative sweep": dict(tilt=1.1, sweep=-math.tau, start=.4),
    "across the seam": dict(first=-.5, last=.6),
    "across the seam, tilted, negative": dict(first=-.5, last=.6, tilt=.7, sweep=-math.tau),
    "ends on the seam": dict(first=0., last=.9),
    "starts at the seam": dict(first=5.1, last=math.tau),
    "wide": dict(first=.1, last=3.0, slopes=(.1, -.1)),
    "nearly a full turn": dict(first=.05, last=6.2, slopes=(.05, -.05), pieces=(2, 2)),
    "thin": dict(first=.3, last=.3005, slopes=(0., 0.)),
    "far from the origin": dict(origin=(2.5e5, -1.3e5, 4.0e4), tilt=.7),
    "small": dict(radius=2e-3, height=4e-3, slopes=(4e-4, -4e-4), levels=(1e-3, 3e-3)),
    "large": dict(radius=400., height=800., slopes=(80., -80.), levels=(200., 600.)),
}


def trim_level(shape, end, angle):
    slope, level = shape.get("slopes", (.2, -.2))[end], shape.get("levels", (.5, 1.5))[end]
    return level+slope*math.cos(angle)


def points_about(shape, world):
    """Points across the face, at its corners and at steps from 0 to a tenth of the face on both sides of every edge."""
    first, last = shape.get("first", .3), shape.get("last", 1.4)
    radius, height = shape.get("radius", 1.), shape.get("height", 2.)
    found = []

    def at(angle, part, scale=1.):
        low, high = trim_level(shape, 0, angle), trim_level(shape, 1, angle)
        found.append(world(angle, low+part*(high-low), scale))
    for a in (.11, .5, .83):
        for part in (.12, .47, .9):
            at(first+a*(last-first), part, 1.03)
    pad = float(lc._PAD)
    steps = (0., 1e-9, 3e-9, 1e-7, .99*pad, 1.05*pad, 1e-3, .03)
    for step in steps:
        for sign in (1, -1):
            part = sign*step*height/(trim_level(shape, 1, last)-trim_level(shape, 0, last))
            at(first+.37*(last-first), part)
            at(first+.61*(last-first), 1-part)
            turn = min(sign*step*math.tau, .4*(last-first))
            at(first+turn, .4)
            at(last-turn, .55)
    for angle in (first, last):
        for part in (0., 1.):
            at(angle, part)
    # The far side of the cylinder and the same heights, above and below, and the axis.
    at((first+last)/2+math.pi, .5)
    found.append(world((first+last)/2, -.1*height))
    found.append(world((first+last)/2, 1.1*height))
    found.append(world(0., height/2, 0.))
    return found


@pytest.mark.parametrize("name", SHAPES)
def test_every_answer_is_the_exact_walks_bit_for_bit(monkeypatch, name):
    shape = SHAPES[name]
    model, face, world = panel(**shape)
    first, last = shape.get("first", .3), shape.get("last", 1.4)
    middle = (first+last)/2
    inside = world(middle, (trim_level(shape, 0, middle)+trim_level(shape, 1, middle))/2)
    cover = warm(model, face, inside)
    points = points_about(shape, world)
    reference = walked(monkeypatch, model, face, points)
    assert [outcome(model, face, point) for point in points] == reference
    assert cover_of(model, face) is cover
    # The cover served the points of the face's middle, and never a point the walk puts on or outside the trim.
    uv = [model._builtin_projection_uv_many(model.faces[face].surface, point.reshape(1, 3))[0][0] for point in points]
    served = [cover.inside(float(u), float(v)) for u, v in uv]
    assert all(served[:9])
    domain = model._material_domain(face)
    for (u, v), one in zip(uv, served):
        if one:
            assert domain.contains_uv(np.array((u, v)), model.tolerance.length, boundary=False)


@pytest.mark.parametrize("seed", range(6))
def test_random_panels_and_points(monkeypatch, seed):
    random = np.random.default_rng(seed)
    first = random.uniform(-3, 3)
    shape = dict(first=first, last=first+random.uniform(.05, 2.5), slopes=tuple(random.uniform(-.2, .2, 2)),
                 pieces=tuple(random.integers(1, 3, 2)), tilt=random.choice((0., random.uniform(0, 1.4))),
                 origin=tuple(random.uniform(-50, 50, 3)), start=random.uniform(-3, 3),
                 sweep=random.choice((1, -1))*math.tau, reverse=bool(random.integers(2)))
    model, face, world = panel(**shape)
    points = [world(random.uniform(shape["first"]-.1, shape["last"]+.1), random.uniform(.2, 1.8), random.uniform(.9, 1.1))
              for _ in range(30)]
    reference = walked(monkeypatch, model, face, points)
    assert [outcome(model, face, point) for point in points] == reference
    many = model.project_to_face_many(face, np.array(points))
    with monkeypatch.context() as patch:
        patch.setattr(lc.CoverUse, "of", classmethod(lambda cls, model, face_id: None))
        exact = model.project_to_face_many(face, np.array(points))
    assert all(a.tobytes() == b.tobytes() for a, b in zip(many, exact))


@pytest.mark.parametrize("bottom, top", [(1, 1), (2, 1), (1, 3), (4, 4), (7, 2)])
def test_the_shapes_of_the_walk_tests_answer_alike(monkeypatch, bottom, top):
    # test_r4_elliptic_domain_reuse, test_r4_projection_stations and test_r4_ellipse_stations set the cover aside,
    # because they count walks: their shapes and points are compared here with the cover on.
    try:
        from tests import test_r4_elliptic_domain_reuse as base
    except ImportError:
        import test_r4_elliptic_domain_reuse as base
    model, face = base._model(bottom=bottom, top=top)
    points = [*base._points(), *(np.asarray((r*math.cos(a), r*math.sin(a), z)) for r in (.9, 1.)
              for a in (.2, .3, .3000001, 1.4) for z in (.4, .6, 1.2, 1.7))]
    warm(model, face, points[0])
    found = [outcome(model, face, point) for point in points]
    assert type(cover_of(model, face)) is lc.LoopCover
    assert found == walked(monkeypatch, model, face, points)


def test_the_boxes_hold_the_trim_and_its_published_points():
    """Every sampled boundary point, moved by the band along either chart direction, is refused by the cover."""
    for shape in SHAPES.values():
        model, face, world = panel(**shape)
        first, last = shape.get("first", .3), shape.get("last", 1.4)
        middle = (first+last)/2
        cover = warm(model, face, world(middle, (trim_level(shape, 0, middle)+trim_level(shape, 1, middle))/2))
        surface = model.faces[face].surface
        band = 2*model.tolerance.length
        for use in model.faces[face].loop:
            for point in np.asarray(model.evaluate_edge_many(use.edge, np.linspace(0, 1, 41))):
                u, v = model._builtin_projection_uv_many(surface, point.reshape(1, 3))[0][0]
                for du, dv in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                    assert not cover.inside(float(u+du*band/(math.tau*surface.radius)), float(v+dv*band/surface.height))


def test_the_rows_are_one_closed_chain_and_every_box_holds_its_chord():
    for shape in SHAPES.values():
        model, face, world = panel(**shape)
        first, last = shape.get("first", .3), shape.get("last", 1.4)
        middle = (first+last)/2
        cover = warm(model, face, world(middle, (trim_level(shape, 0, middle)+trim_level(shape, 1, middle))/2))
        for rows in cover.copies:
            assert all(row[5] == following[4] for row, following in zip(rows, rows[1:]+rows[:1]))
            assert all(low < min(a, b) and max(a, b) < high and left < right for left, right, low, high, a, b in rows)
        edges = len(model.faces[face].loop)
        assert len(cover.copies[0]) >= 2*edges          # every edge and every connector


def test_the_cover_replaces_the_second_walk():
    model, face, world = panel()
    points = [world(a, z) for a in (.6, .9, 1.1) for z in (.95, 1.05, 1.15)]
    with counting() as walks:
        model.project_to_face(face, points[0])
        assert len(walks) == 1 and type(cover_of(model, face)) is lc.LoopParts
        for point in points[1:]:
            model.project_to_face(face, point)
        assert len(walks) == 1 and type(cover_of(model, face)) is lc.LoopCover
        fresh, other, _ = panel()
        del walks[:]
        fresh.project_to_face_many(other, np.array(points))
        assert len(walks) == 1


def test_an_outside_or_boundary_answer_does_not_start_a_cover():
    model, face, world = panel()
    for point in (world(2.5, 1.), world(.3, 1.), world(.9, 1.9)):
        model.project_to_face(face, point)
    assert cover_of(model, face) is None


def _move_vertex(model, face):
    model._vertices[model.edges[model.faces[face].loop[1].edge].start].position.flags.writeable = True
    model._vertices[model.edges[model.faces[face].loop[1].edge].start].position[2] += .125


def _bump_arc(model, face):
    curve = model.edges[model.faces[face].loop[0].edge].curve
    object.__setattr__(curve, "sweep_angle", curve.sweep_angle*.5)


def _bump_surface(model, face):
    object.__setattr__(model.faces[face].surface, "radius", 1.0625)


def _provenance(model, face):
    curve = model.edges[model.faces[face].loop[0].edge].curve
    object.__setattr__(curve, "reversal_of", dataclasses.replace(curve))


@pytest.mark.parametrize("change", [_move_vertex, _bump_arc, _bump_surface, _provenance])
def test_a_face_changed_in_place_is_not_answered_from_the_old_boxes(monkeypatch, change):
    model, face, world = panel()
    points = [world(.9, z) for z in (.8, 1., 1.2)]
    warm(model, face, points[1])
    change(model, face)
    held = model._material_domain_cache[("cover", face)][0]
    assert lc.face_content(model, model.faces[face]) != held
    reference = walked(monkeypatch, model, face, points)
    assert [outcome(model, face, point) for point in points] == reference


def test_edits_and_rolled_back_edits_leave_no_old_boxes():
    model, face, world = panel()
    point = world(.9, 1.)
    warm(model, face, point)
    before = outcome(model, face, point)
    with pytest.raises(RuntimeError):
        with model.transaction():
            assert lc.CoverUse.of(model, face) is None          # nothing is served while an edit is open
            model.add_point(9., 9., 9.)
            raise RuntimeError("roll back")
    assert cover_of(model, face) is None
    with counting() as walks:
        assert outcome(model, face, point) == before
    assert len(walks) == 1


def test_a_failed_revision_reused_by_another_edit_is_told_apart():
    """The key is the content: the same revision number with another tolerance or shape finds nothing."""
    model, face, world = panel()
    warm(model, face, world(.9, 1.))
    entry = model._material_domain_cache[("cover", face)]
    other, same, _ = panel(slopes=(.2, -.1))
    other._material_domain_cache[("cover", same)] = entry
    assert lc.CoverUse.of(other, same).state is None
    twin, again, _ = panel()
    twin._material_domain_cache[("cover", again)] = entry
    assert lc.CoverUse.of(twin, again).state is entry[1]


def test_faces_out_of_scope_are_walked():
    from anygeometry.generators import cone, cylinder

    for model in (cylinder(1., 3., circumferential_segments=6), cone(.5, 1.5, 3., circumferential_segments=6)):
        face = sorted(model.faces)[0]
        assert lc.CoverUse.of(model, face) is None
    model, face, _ = panel()
    assert lc.CoverUse.of(model, face) is not None
    record = model._faces[face]
    surface = dataclasses.replace(record.surface, sweep_angle=math.nextafter(math.tau, 0.))
    model._faces[face] = dataclasses.replace(record, surface=surface)
    assert lc.CoverUse.of(model, face) is None


def test_contexts_recorders_hooks_and_limits_send_every_query_to_the_walk(monkeypatch):
    model, face, world = panel()
    warm(model, face, world(.9, 1.))
    with experimental_trim_membership():
        walks = []
        monkeypatch.setattr(lc.CoverUse, "of", classmethod(lambda cls, *a: walks.append(a)))
        try:
            model.project_to_face(face, world(.9, 1.))
        except GeometryError:
            pass
        assert walks == []
    monkeypatch.undo()
    with collect_runtime_diagnostics():
        assert lc.CoverUse.of(model, face) is None
    seen = []
    model._change_hooks.append(lambda *a, **k: seen.append(lc.CoverUse.of(model, face)))
    model.add_point(5., 5., 5.)
    assert seen and not any(seen)
    model._change_hooks.clear()
    assert lc.CoverUse.of(model, face) is not None
    from anygeometry import material_arrangement as ma, r4_trim_membership as tm
    for variable, value in ((al._CLOSURE, 0.), (ma._PREDICATE_LEDGER, []), (ma._MAIN_ANSWERS, []),
                            (ma._CONTEXTS_OFF_ROUTE, True), (tm._persisting, True), (tm._coverage, [])):
        token = variable.set(value)
        try:
            assert lc.CoverUse.of(model, face) is None
        finally:
            variable.reset(token)
    for module, name in ((ep, "_MAX_OPERATIONS"), (al, "_RENEW_OPERATIONS"), (al, "_CLEARANCE_VISITS")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, getattr(module, name)-1)
            assert lc.CoverUse.of(model, face) is None
    with monkeypatch.context() as patch:
        patch.setattr(al, "_hull", lambda *points: None)
        assert lc.CoverUse.of(model, face) is None


def test_undecidable_numbers_are_not_inside():
    model, face, world = panel()
    cover = warm(model, face, world(.9, 1.))
    for u, v in ((math.nan, .5), (.15, math.nan), (math.inf, .5), (.15, -math.inf)):
        assert not cover.inside(u, v)


def test_a_cover_holds_only_floats_and_is_shared_by_threads(monkeypatch):
    model, face, world = panel(first=-.5, last=.6)
    points = [world(a, z) for a in np.linspace(-.4, .5, 6) for z in (.9, 1., 1.1)]
    reference = walked(monkeypatch, model, face, points)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda point: outcome(model, face, point), points)) == reference
    rows = cover_of(model, face).copies
    assert type(rows) is tuple and all(type(row) is tuple and set(map(type, row)) == {float} for copy in rows for row in copy)


def test_the_sector_incidence_opt_in_sends_queries_to_the_walk():
    # With the opt-in the walk's input range is stricter: a refusal must not become an answer.
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
    model, face, world = panel(origin=(1e-30, 0., 0.))
    point = world(.9, 1.)
    warm(model, face, point)
    with experimental_sector_endpoint_incidence():
        kept = outcome(model, face, point)
        fresh, other, where = panel(origin=(1e-30, 0., 0.))
        assert kept == outcome(fresh, other, where(.9, 1.)) and len(kept) == 2
        assert lc.CoverUse.of(model, face) is None


def visits(model, face, uv):
    """The visits of the walk at ``uv`` (its clearance tests, one a visit), seen by a profile hook, and its verdict."""
    domain, calls, code = model._material_domain(face), [], al.AngularLoop._clear.__code__
    bound = al.AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
    previous = sys.getprofile()
    sys.setprofile(lambda frame, event, arg: calls.append(1) if event == "call" and frame.f_code is code else None)
    try:
        verdict = bound.classify(np.array(uv), model.tolerance.length)
    finally:
        sys.setprofile(previous)
    return verdict, len(calls)


def flat_top_panel(radius, amplitude, length=None):
    """Two rulings and two arcs that are steep but level in their middle (.85), where the walk needs the most visits."""
    from anygeometry.tolerance import TolerancePolicy
    model = (GeometryModel() if length is None else
             GeometryModel(tolerance=TolerancePolicy(length=length, merge_length=100*length)))
    turn = min(1.1, math.sqrt(3.6*radius/amplitude))
    first, last, ends = .85-turn/2, .85+turn/2, []
    for level, a in ((.5*radius-amplitude, amplitude), (1.6*radius+amplitude, -amplitude)):
        arc = EllipticArc((0., 0., level), (radius, 0., a*math.cos(.85)), (0., radius, a*math.sin(.85)), first, last-first)
        points = [model.add_point(*map(float, arc.evaluate(np.asarray((t,)))[0])) for t in (0., 1.)]
        ends.append((*points, model.add_curve(*points, arc)))
    (a, b, low), (d, c, high) = ends
    seam = .85-math.pi
    surface = Cylinder((0., 0., 0.), (0., 0., 1.), (math.cos(seam), math.sin(seam), 0.), radius, 2*radius,
                       sweep_angle=math.tau)
    face = model.add_face([low, model.add_line(b, c), high, model.add_line(d, a)], surface=surface)
    return model, face, lambda angle, level: (radius*math.cos(angle), radius*math.sin(angle), level*radius)


@pytest.mark.parametrize("radius, amplitude, length", [(1e-3, 1e5, None), (1., 1e8, 1e-6)])
def test_where_the_walk_refuses_at_its_visit_limit_nothing_is_served(monkeypatch, radius, amplitude, length):
    # Review finding: a kept cover answered close to the arc's level middle, where the walk refuses.
    model, face, world = flat_top_panel(radius, amplitude, length)
    for _ in range(2):
        outcome(model, face, world(.85, 1.05))
    assert cover_of(model, face) is False
    # Without the visit bound a cover would be formed and hold a point where the walk refuses.
    domain = model._material_domain(face)
    bound = al.AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
    assert bound.classify(np.array((.5, .525)), model.tolerance.length) == "Interior"
    with monkeypatch.context() as patch:
        patch.setattr(lc, "_arc_visits", lambda *args: 0)
        unbounded = lc.loop_cover(lc.loop_parts(domain, model.tolerance.length))
    level = min(row[2] for row in unbounded.copies[0] if row[4] > .6 and row[0] < .5 < row[1])
    assert unbounded.inside(.5, math.nextafter(level, 0.))
    with pytest.raises(GeometryError, match="could not be certified"):
        visits(model, face, (.5, math.nextafter(level, 0.)))


def notched_panel(center, u, v, start, sweep):
    """A panel of the cylinder of radius 1/100 with a notch: the given arc, a step down to a level arc and up to
    a level arc over both. Returns the angle at which the arc ends as well."""
    radius, model = .01, GeometryModel()

    def add(arc):
        ends = [model.add_point(*map(float, arc.evaluate(np.asarray((t,)))[0])) for t in (0., 1.)]
        return (*ends, model.add_curve(*ends, arc))

    def level_arc(z, a, b):
        return EllipticArc((0., 0., z), (radius, 0., 0.), (0., radius, 0.), a, b-a)
    given = EllipticArc(center, u, v, start, sweep)
    first, middle = (math.atan2(*given.evaluate(np.asarray((t,)))[0][1::-1]) for t in (0., 1.))
    last = middle+.8
    (a, b, arc), (c, d, low), (f, e, high) = (
        add(given), add(level_arc(.5*radius, middle, last)), add(level_arc(1.5*radius, first, last)))
    seam = (first+last)/2-math.pi
    face = model.add_face(
        [arc, model.add_line(b, c), low, model.add_line(d, e), high, model.add_line(f, a)],
        surface=Cylinder((0., 0., 0.), (0., 0., 1.), (math.cos(seam), math.sin(seam), 0.), radius, 2*radius,
                         sweep_angle=math.tau))
    return model, face, middle, lambda angle, z: (radius*math.cos(angle), radius*math.sin(angle), z)


def test_an_arc_that_is_no_plane_cut_of_the_cylinder_is_walked(monkeypatch):
    # Review finding: a short piece of an ellipse a million times wider than the cylinder. The walk's box of its radii
    # holds 0 down to tiny pieces, so at the arc's height it refuses at its visit limit, where a kept cover answered.
    wide, half = 2.**20, 1e-9
    short = math.sqrt(1-(wide*math.sin(half))**2)/math.cos(half)
    model, face, middle, world = notched_panel(
        (0., 0., .008), (wide*.01, 0., 0.), (0., short*.01, 0.), math.pi/2-half, 2*half)
    for _ in range(2):
        assert len(outcome(model, face, world(middle+.3, .01))) == 3
    assert cover_of(model, face) is False
    point = world(middle+.3, .008)
    assert outcome(model, face, point) == walked(monkeypatch, model, face, [point])[0]
    assert "could not be certified" in outcome(model, face, point)[1]


@pytest.mark.parametrize("change, limit, served", [
    (0., None, True), (2.**-40, None, True), (2.**-22, None, True), (2.**-22, 2.**-24, False)])
def test_plane_cuts_with_rounded_numbers_are_served(monkeypatch, change, limit, served):
    # An arc whose radius squared is off by ``change/2`` of itself, with the limit of a plane cut as it is and below that.
    if limit is not None:
        monkeypatch.setattr(lc, "_ROUND", Fraction(limit))
    half, r = .1, .01*(1+change/4)
    model, face, middle, world = notched_panel(
        (0., 0., .008), (r, 0., .002), (0., r, .001), math.pi/2-half, 2*half)
    inside = world(middle+.3, .01)
    for _ in range(2):
        outcome(model, face, inside)
    assert (type(cover_of(model, face)) is lc.LoopCover) == served
    points = [inside, world(middle+.3, .008), world(middle+.01, .0081), world(middle-.1, .0125), world(middle-.1, .0085)]
    assert [outcome(model, face, point) for point in points] == walked(monkeypatch, model, face, points)


@pytest.mark.parametrize("radius, amplitude", [(1., .3), (1., 30.), (1., 1e3), (1e-3, 3e-2), (1e-4, 3e-4)])
def test_the_walk_stays_within_the_visits_proved_when_the_cover_is_formed(monkeypatch, radius, amplitude):
    model, face, world = flat_top_panel(radius, amplitude)
    proved, original = [], lc._arc_visits
    monkeypatch.setattr(lc, "_arc_visits", lambda *args: proved.append(original(*args)) or proved[-1])
    cover = warm(model, face, world(.85, 1.05))
    close = [(u, v) for rows in cover.copies for left, right, low, high, _, _ in rows
             for u in (math.nextafter(left, -1.), (left+right)/2, math.nextafter(right, 2.))
             for v in (math.nextafter(low, -1.), (low+high)/2, math.nextafter(high, 2.))
             if cover.inside(u, v)]
    assert len(close) > 8 and len(proved) == 2 and sum(proved)+2 <= lc._VISITS
    for uv in close[::max(1, len(close)//12)]:
        verdict, count = visits(model, face, uv)
        assert verdict == "Interior" and count <= sum(proved)+2


def test_the_plane_cut_limit_reads_the_slope_of_the_radius_and_the_depth_is_bounded():
    from types import SimpleNamespace

    def bounds(center, u, v):
        span = SimpleNamespace(coefficients=(center, u, v, Fraction(0), Fraction(1)), alias_span=None,
                               published_widths=lambda engine: (0, 0, 0))
        return lc._arc_bounds(span, None, Fraction(1))
    zero, one, off, along = Fraction(0), Fraction(1), Fraction(3, 5), Fraction(4, 5)
    assert bounds((zero, zero, zero), (one, zero, zero), (zero, one, zero)) is not None
    # The mean of the radius squared is 1 in both, but it is not constant.
    assert bounds((off, zero, zero), (along, zero, zero), (zero, along, zero)) is None
    assert bounds((zero, zero, zero), (Fraction(7, 5), zero, zero), (zero, Fraction(1, 5), zero)) is None
    steep = SimpleNamespace(coefficients=((zero,)*3, (one, zero, Fraction(10**25)), (zero, one, zero), zero, one))
    assert lc._arc_visits(steep, one, one, zero, 10**30) == 10**30+1


def test_where_the_walk_gives_up_on_a_long_tilted_cylinder_the_true_answer_is_given(monkeypatch):
    # The accepted difference (owner decision 2026-12-23): the walk needs more visits for long rulings that are not
    # parallel to a world axis. Just below its limit at the first point, it refuses at the second.
    x, y, axis = _frame(1.2)
    first, last, height, steps = 1.3, 1.5, 2700., (560., 250., 130., 80., 40., 20.)

    def world(angle, level):
        return math.cos(angle)*x+math.sin(angle)*y+level*axis

    def tilted_tower():
        model = GeometryModel()
        ends = []
        for level in (.3*height, .7*height):
            arc = EllipticArc(tuple(level*axis), tuple(x), tuple(y), first, last-first)
            points = [model.add_point(*map(float, arc.evaluate(np.asarray((t,)))[0])) for t in (0., 1.)]
            ends.append((*points, model.add_curve(*points, arc)))
        (a, b, low), (d, c, high) = ends
        loop, at, level = [low, model.add_line(b, c), high], d, .7*height
        for step in steps[:-1]:
            level -= step
            point = model.add_point(*map(float, world(first, level)))
            loop.append(model.add_line(at, point))
            at = point

        def support(angle):
            return Cylinder((0., 0., 0.), tuple(axis), tuple(math.cos(angle)*x+math.sin(angle)*y), 1., height,
                            sweep_angle=math.tau)
        face = model.add_face([*loop, model.add_line(at, a)], surface=support((first+last)/2-math.pi))
        model._faces[face] = dataclasses.replace(model._faces[face], surface=support(0.))
        return model, face
    model, face = tilted_tower()
    warm(model, face, world(1.4, .5*height))
    u, v = .206902380227652, .31
    point = world(u*math.tau, v*height)
    found, uv, distance = model.project_to_face(face, point)
    # Inside by the numbers: between the two rulings and between the two level cuts.
    assert first < uv[0]*math.tau < last and .3 < uv[1] < .7
    assert np.linalg.norm(found-point) < 1e-9 and distance < 1e-9
    refusal, = walked(monkeypatch, model, face, [point])
    assert len(refusal) == 2 and "could not be certified" in refusal[1]
    fresh, other = tilted_tower()
    assert outcome(fresh, other, point) == refusal


def test_the_visit_and_depth_limits_are_those_of_the_walk():
    # Literals of the walk: the bound of an arc's visits is measured against them.
    import dis
    numbers = [step.argval for step in dis.get_instructions(al.AngularLoop._classify) if type(step.argval) is int]
    assert numbers.count(lc._VISITS) == 2 and 54 in numbers


def test_a_loop_of_very_many_edges_is_walked():
    model, face, world = panel(pieces=(60, 60))
    for angle in (.8, .9, 1.):
        outcome(model, face, world(angle, 1.))
    assert cover_of(model, face) is False


def test_the_parts_of_another_support_object_are_not_used():
    # An equal copy of the face takes over; the first support is then changed. Its parts must not form a cover.
    from dataclasses import replace
    model, face, world = panel(slopes=(.45, -.45))
    point = world(.9, 1.)
    outcome(model, face, point)
    assert type(cover_of(model, face)) is lc.LoopParts
    old = model._faces[face]
    model._faces[face] = replace(old, surface=replace(old.surface), parameterization=None)
    object.__setattr__(old.surface, "height", 3.)
    use = lc.CoverUse.of(model, face)
    assert use.state is None and not use.inside(.5, .5)
    want = panel(slopes=(.45, -.45))
    warm(model, face, point)
    assert outcome(model, face, point) == outcome(want[0], want[1], point)


def test_the_content_key_keeps_its_parts_apart():
    # A separator inside the numbers must not make two contents alike: the key keeps the parts themselves.
    model, face, _ = panel()
    content = lc.face_content(model, model._faces[face])
    assert type(content) is tuple and all(type(part) is bytes for part in content)
    merged = (content[0]+b"|"+content[1], *content[2:])
    assert b"|".join(merged) == b"|".join(content) and merged != content


def test_a_subclassed_model_is_walked():
    model, face, world = panel()
    warm(model, face, world(.9, 1.))
    model.__class__ = type("Other", (type(model),), {})
    assert lc.CoverUse.of(model, face) is None
