"""Strict audit of faces trimmed by a curve between two NURBS surfaces.

The contract is the one of ``section_audit``: two faces are closer than the tolerance only within 8 tolerances of a shared vertex or
edge. The good models share the whole curve; the bad ones are the same models with one thing wrong, or shapes whose distances are
known by hand. Distances of random surfaces are sampled here with own formulas, not with those of the library.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as Q
from functools import cache
import json
import math

import numpy as np
import pytest

from anygeometry import GeometryModel, strict_audit
from anygeometry._same_support_audit import _Cells
from anygeometry import _shared_curve_audit as shared
from anygeometry.joint_edges import declare_joint_edge
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_intersection_curve import intersection_curve_operation
from anygeometry.section_audit import Work, _charging, edge_edge, edge_face, shell_faces, vertex_face
from anygeometry.serialization import from_dict, to_dict
from _curve_face_cases import SHEET, SHEET2, Builder, curve, parabola, scalar_parabola, wall
from test_nurbs_pair_publication import bow_half_deck, knots, ruled

TOL = 1e-9


# --------------------------------------------------------------------------------------------------------- the models
class Shared(Builder):
    """A builder that takes the vertices the model already has at a place."""

    def vertex(self, p):
        p = tuple(map(float, p))
        if p not in self.vertices:
            x = [float(c) for c in self.surface.exact_point(*map(Q, p))]
            near = [v.id for v in self.model.vertices.values() if math.dist(v.position, x) < 1e-8]
            self.vertices[p] = near[0] if near else self.model.add_point(*x)
        return self.vertices[p]


def ends(surface, shape):
    return sorted(tuple(map(float, p)) for p in shape.for_support(surface).chart([0., 1.]))


def back(use):
    return use[0], not use[1]


def declare(model):
    for edge in list(model.edges):
        if len(model.faces_using_edge(edge)) > 1 and len(model.sheets_using_edge(edge)) > 1:
            declare_joint_edge(model, edge, TOL)
    return model


def half_bow(parts=('below', 'above', 'deck'), shares=True, declared=True, swap=False, deck_by=0.):
    """The bow of slice N4, cut by half a deck. Not ``shares``: the deck has an own edge on the same curve, on own vertices.

    ``deck_by`` lifts the deck, with its own curve on the bow; the bow is still cut at the old place.
    """
    bow, deck = bow_half_deck()
    shape = curve(deck, bow) if swap else curve(bow, deck)
    model, made = GeometryModel(), {}
    on_bow = Shared(bow, model)
    a, b = ends(bow, shape)
    joint = on_bow.curve(shape.for_support(bow), a, b)
    if 'below' in parts:
        made['below'] = on_bow.face([back(joint), *on_bow.chain(a, (0., 0.), (1., 0.), b)])
    if 'above' in parts:
        made['above'] = on_bow.face([joint, *on_bow.chain(b, (1., 1.), (0., 1.), a)])
    if deck_by:
        deck = lifted(deck, deck_by)
        shape = curve(bow, deck)
    aft, fore = ends(deck, shape)
    if 'deck' in parts:
        on_deck = Shared(deck, model) if shares else Builder(deck, model)
        if shares:
            edge = model.edges[joint[0]]
            start = edge.start if joint[1] else edge.end
            run = joint if on_deck.vertex(aft) == start else back(joint)
        else:
            run = on_deck.curve(shape.for_support(deck), aft, fore)
        made['deck'] = on_deck.face([run, *on_deck.chain(fore, (0., 0.), aft)])
    shells = [made[k] for k in ('below', 'above') if k in made]
    if shells:
        model.add_sheet(tuple(shells))
    if 'deck' in made:
        model.add_sheet((made['deck'],))
    if declared:
        declare(model)
    return model, made, joint[0]


def lifted(surface, by):
    return NurbsSurface(surface.degree_u, surface.degree_v, surface.knots_u, surface.knots_v,
                        tuple(tuple((x, y, z+by) for x, y, z in row) for row in surface.controls), surface.weights)


def crossing(first, second, shape, faces='abcd', shares=True, declared=True):
    """Two surfaces that a curve cuts from side to side (u = 0 to 1) in each chart: a, b on the first and c, d on the second."""
    model, made, joint = GeometryModel(), {}, None
    for surface, names in (first, 'ab'), (second, 'cd'):
        on = Shared(surface, model)
        p, q = ends(surface, shape)
        if joint is None or not shares:
            if joint is not None:
                on = Builder(surface, model)
            run = on.curve(shape.for_support(surface), p, q)
            joint = run[0]
        else:
            edge = model.edges[joint]
            run = joint, edge.start == on.vertex(p)
        sheet = []
        if names[0] in faces:
            made[names[0]] = on.face([back(run), *on.chain(p, (0., 0.), (1., 0.), q)])
            sheet.append(made[names[0]])
        if names[1] in faces:
            made[names[1]] = on.face([run, *on.chain(q, (1., 1.), (0., 1.), p)])
            sheet.append(made[names[1]])
        if sheet:
            model.add_sheet(tuple(sheet))
    if declared:
        declare(model)
    return model, made, joint


WALL = wall(((0., .375), (.5, .125), (1., .375)))


def sheet_and_wall(**options):
    return crossing(SHEET, WALL, parabola(), **options)


def leaning(degrees, over=(0., 1.)):
    """A bent strip through a parabola on the sheet, at an angle to it (in the middle; a little less at its sides)."""
    c, s = (.25*f(math.radians(degrees)) for f in (math.cos, math.sin))
    return NurbsSurface(2, 1, knots(2), knots(1), tuple(((x, y-c, -s), (x, y+c, s)) for x, y in (
        (over[0], .5), ((over[0]+over[1])/2, .4), (over[1], .5))))


def tunnel():
    """z = 4 (y - 1/4)(y - 3/4) over the sheet: it meets the sheet along y = 1/4 and y = 3/4."""
    return NurbsSurface(1, 2, knots(1), knots(2), tuple(tuple((x, y, z) for y, z in ((0., .75), (.5, -1.25), (1., .75)))
                                                         for x in (0., 1.)))


def assert_clean(model):
    for each in model, from_dict(json.loads(json.dumps(to_dict(model)))):
        report = strict_audit(each)
        assert report.clean and report.verified, [(str(issue.code), issue.entities) for issue in report.issues][:8]


def refused(model):
    report = strict_audit(model)
    return not report.clean


# ------------------------------------------------------------------------------------------------------- the good models
def test_half_a_bow_with_half_a_deck_audits_clean_also_after_save_and_reload():
    model, made, joint = half_bow()
    assert len(made) == 3 and len(model.faces_using_edge(joint)) == 3
    assert_clean(model)


@pytest.mark.parametrize('parts', [('below', 'deck'), ('above', 'deck'), ('below', 'above'), ('deck',)])
def test_parts_of_the_bow_audit_clean(parts):
    assert_clean(half_bow(parts)[0])


def test_the_order_of_the_two_surfaces_does_not_matter():
    assert_clean(half_bow(swap=True)[0])


@pytest.mark.parametrize('faces', ['ac', 'bd', 'ab', 'abc', 'abcd'])
def test_a_sheet_and_a_wall_along_a_parabola_audit_clean(faces):
    assert_clean(sheet_and_wall(faces=faces)[0])


@pytest.mark.parametrize('degrees', [30., 60., 120., 150.])
def test_a_leaning_strip_audits_clean(degrees):
    strip = leaning(degrees)
    assert_clean(crossing(SHEET, strip, curve(SHEET, strip))[0])


def test_a_second_crossing_outside_both_faces_does_no_harm():
    """Of the tunnel and the sheet, only what is before y = 1/4: they meet again in y = 3/4, where neither face is."""
    second = tunnel()
    shape = next(c for c in map(lambda k: at_crossing(SHEET, second, k), (0, 1)) if ends(SHEET, c)[0][1] < .5)
    assert_clean(crossing(SHEET, second, shape, faces='ac')[0])


@cache
def at_crossing(first, second, index):
    from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
    from test_nurbs_pair_publication import owner
    return NurbsSurfaceIntersectionCurve(owner(first, second, index))


# -------------------------------------------------------------------------------------------------------- the bad models
def test_a_joint_that_is_not_shared_is_not_clean():
    assert refused(half_bow(('below', 'deck'), shares=False)[0])
    assert refused(sheet_and_wall(faces='ac', shares=False)[0])


def test_a_deck_moved_by_a_millionth_is_not_clean():
    """The deck ends on the bow 1e-6 beside the edge where the bow is cut: it touches the bow where nothing is shared."""
    model, made, _joint = half_bow(('below', 'above', 'deck'), shares=False, deck_by=1e-6)
    assert refused(model)
    answers = [shell_faces(model, made['deck'], made[k], TOL, Work()) for k in ('below', 'above')]
    assert True not in answers


def test_two_faces_with_a_common_edge_need_no_declaration():
    """As for plates: a declaration says that three faces and more belong together."""
    from anygeometry.joint_edges import query_joint_edge
    model, _made, joint = sheet_and_wall(faces='ac', declared=False)
    assert not query_joint_edge(model, joint).declared and strict_audit(model).clean
    plates = GeometryModel()
    v = [plates.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 1), (0, 0, 1))]
    joint = plates.add_line(v[0], v[1])
    for ring in (1, 2, 3, 0), (1, 4, 5, 0):
        plates.add_sheet((plates.add_face([joint, *(plates.add_line(v[i], v[k]) for i, k in zip(ring, ring[1:]))]),))
    assert not query_joint_edge(plates, joint).declared and strict_audit(plates).clean


def test_a_joint_of_four_faces_that_is_not_declared_is_not_clean():
    model, _made, _joint = sheet_and_wall(declared=False)
    assert refused(model)


def test_a_face_left_out_of_a_declared_joint_is_not_clean():
    model, _made, joint = sheet_and_wall(faces='abc')
    assert strict_audit(model).clean
    on = Shared(WALL, model)
    p, q = ends(WALL, parabola())
    run = joint, model.edges[joint].start == on.vertex(p)
    model.add_sheet((on.face([run, *on.chain(q, (1., 1.), (0., 1.), p)]),))
    assert refused(model)


@pytest.mark.parametrize('shares', [2, 1])
def test_a_curve_of_two_edges_must_be_shared_whole(shares):
    """The parabola in two edges, up to x = 1/2 and from there. The wall has both, or the first and its own copy of the second."""
    whole = parabola()
    halves = [replace(whole, domain=part) for part in ((0., .5), (.5, 1.))]
    model, faces, first = GeometryModel(), [], None
    for surface in SHEET, WALL:
        on = Shared(surface, model)
        own = whole.for_support(surface)
        p, m, q = (tuple(map(float, point)) for point in own.chart([0., .5, 1.]))
        runs = []
        for k, (part, a, b) in enumerate(zip(halves, (p, m), (m, q))):
            if first is None or k >= shares:
                runs.append((model.add_curve(on.vertex(a), on.vertex(b), part.for_support(surface)), True))
            else:
                runs.append((first[k][0], True))
        first = first or runs
        low, high = ((0., 0.), (1., 0.)) if p[0] < q[0] else ((1., 0.), (0., 0.))
        faces.append(on.face([*runs, *on.chain(q, high, low, p)]))
        model.add_sheet((faces[-1],))
    declare(model)
    assert (shell_faces(model, *faces, TOL, Work()) is True) is (shares == 2)
    assert refused(model) is (shares == 1)


@pytest.mark.parametrize('faces', ['bd', 'bc', 'ad'])
def test_a_second_crossing_in_a_face_is_not_clean(faces):
    """The sheet and the tunnel share the edge at y = 1/4 and meet again in y = 3/4 (in the faces b and d)."""
    second = tunnel()
    shape = next(c for c in map(lambda k: at_crossing(SHEET, second, k), (0, 1)) if ends(SHEET, c)[0][1] < .5)
    model, made, _joint = crossing(SHEET, second, shape, faces=faces)
    answer = shell_faces(model, *made.values(), TOL, Work())
    if faces == 'bd':
        assert answer is None and refused(model)
    else:                                                               # one of the two faces ends before it: no contact there
        assert answer in (True, None)


@pytest.mark.parametrize('swap', [False, True])
def test_a_curve_that_only_one_of_the_faces_has_as_an_edge_is_no_joint(swap):
    """The strip of the sheet between y = 1/4 and 3/4 and the tunnel before 1/4 share the first edge; the second is the strip's."""
    second = tunnel()
    shapes = sorted((at_crossing(SHEET, second, k) for k in (0, 1)), key=lambda c: ends(SHEET, c)[0][1])
    model, runs = GeometryModel(), []

    def strip():
        on = Shared(SHEET, model)
        places = [ends(SHEET, shape) for shape in shapes]
        runs[:] = [on.curve(shape.for_support(SHEET), *place) if k >= len(runs) else (
            runs[k], model.edges[runs[k]].start == on.vertex(place[0])) for k, (shape, place) in enumerate(zip(shapes, places))]
        (a, b), (d, c) = places
        return on.face([runs[0], *on.chain(b, c), back(runs[1]), *on.chain(d, a)])

    def floor():
        on = Shared(second, model)
        p, q = ends(second, shapes[0])
        if runs:
            run = runs[0][0], model.edges[runs[0][0]].start == on.vertex(p)
        else:
            run = on.curve(shapes[0].for_support(second), p, q)
            runs.append(run[0])
        return on.face([back(run), *on.chain(p, (0., 0.), (1., 0.), q)])
    faces = [make() for make in ((floor, strip) if swap else (strip, floor))]
    model.add_sheet((faces[0],))
    model.add_sheet((faces[1],))
    works = Work(), Work()
    assert [shell_faces(model, *pair, TOL, work) for pair, work in zip((faces, faces[::-1]), works)] == [True, True]
    assert (works[0].boxes, works[0].subdivisions) == (works[1].boxes, works[1].subdivisions)
    assert_clean(model)


def test_only_one_of_two_common_curves_shared_is_not_clean():
    second = tunnel()
    shapes = [at_crossing(SHEET, second, k) for k in (0, 1)]
    joint = shared._Joint
    for used, clean in ((shapes, True), (shapes[:1], False), (shapes[1:], False)):
        work = Work(200000, 32)
        work.memory = {}
        with intersection_curve_operation(), _charging(work):
            found = shared._surfaces_meet(joint([shared.Proof(c) for c in used]), (((0., 1.), (0., 1.)),)*2, 1e-6,
                                          [_Cells(SHEET), _Cells(second)], work)
        assert (found is not None) is clean


@pytest.mark.parametrize('degrees, clean', [(2., False), (5., False), (45., True), (135., True), (175., False)])
def test_a_flat_crossing_is_refused(degrees, clean):
    """At 5 degrees, points 1 tolerance apart are up to 11 tolerances from the line: beyond the joint ball of 8."""
    strip = leaning(degrees)
    model, made, _joint = crossing(SHEET, strip, curve(SHEET, strip))
    assert (shell_faces(model, made['b'], made['d'], TOL, Work()) is True) is clean


def test_a_curve_of_the_scalar_route_is_refused():
    shape, first = scalar_parabola(), SHEET2
    assert not shared.is_shared(shape)
    made = Shared(first)
    p, q = ends(first, shape)
    run = made.curve(shape.for_support(first), p, q)
    made.model.add_sheet((made.face([back(run), *made.chain(p, (0., 0.), (1., 0.), q)]),
                          made.face([run, *made.chain(q, (1., 1.), (0., 1.), p)])))
    assert refused(made.model)


# ----------------------------------------------------------------------------------------------- edges and vertices beside it
def test_edges_that_leave_the_curve_are_clear_of_the_other_face():
    model, made, joint = sheet_and_wall()
    for name, others in (('a', 'cd'), ('c', 'ab')):
        for use in model.faces[made[name]].loop:
            for other in others:
                if use.edge != joint:
                    assert edge_face(model, use.edge, made[other], TOL) is True
                assert edge_edge(model, use.edge, joint, TOL) is True or use.edge == joint


@pytest.mark.parametrize('above, answer', [(0., None), (5e-10, None), (1e-3, True)])
def test_an_edge_that_comes_back_to_the_other_face_is_refused(above, answer):
    """A line on the wall (z = v - 1/4) that ends so much above the sheet, between the ends of the curve."""
    model, made, _joint = sheet_and_wall(faces='ab')
    line, _forward = Builder(WALL, model).edge((.25, .5), (.75, .25+above))
    for name in 'ab':
        assert edge_face(model, line, made[name], TOL) is answer


def test_a_vertex_beside_the_face_gets_an_answer():
    model, made, _joint = sheet_and_wall(faces='a')
    for point, answer in (((.5, .1, .5), True), ((.5, .1, 0.), None), ((.5, .3, 0.), None), ((.5, .9, 0.), True)):
        assert vertex_face(model, model.add_point(*point), made['a'], TOL) is answer


def test_a_vertex_gets_an_answer_wherever_the_loop_of_the_face_starts():
    on = Shared(SHEET)
    p, q = ends(SHEET, parabola())
    run = back(on.curve(parabola().for_support(SHEET), p, q))
    rest = on.chain(p, (0., 0.), (1., 0.), q)
    for loop in ([run, *rest], [*rest, run]):
        face = on.face(loop)
        for y, answer in (.3, None), (.9, True):
            assert vertex_face(on.model, on.model.add_point(.5, y, 0.), face, TOL) is answer


def test_two_segments_from_one_vertex_whose_other_ends_are_close_are_decided_as_before():
    on = Builder(SHEET)
    edges = [on.chain((0., 0.), tip)[0][0] for tip in ((0., 3e-9), (.4e-9, 3e-9))]
    work = Work()
    assert edge_edge(on.model, *edges, TOL, work) is True
    assert work.boxes == 260


def test_segments_on_two_surfaces_whose_vertices_round_towards_each_other_are_decided_as_before():
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    model, edges = GeometryModel(), []
    for surface, at, away, by in (SHEET, .5, .1, .25e-9), (SHEET2, .5+1.25e-9, .9, -.25e-9):
        line = CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), ((at, .5), (away, .5))))
        x, y = (np.asarray(line.evaluate(t), dtype=float) for t in (0., 1.))
        edges.append(model.add_curve(model.add_point(*(x+(by, 0., 0.))), model.add_point(*y), line))
    gap = model.edges[edges[1]].curve.evaluate(0.)-model.edges[edges[0]].curve.evaluate(0.)
    assert 1.2e-9 < np.linalg.norm(gap) < 1.3e-9
    work = Work()
    assert edge_edge(model, *edges, TOL, work) is True and work.boxes == 4


# ------------------------------------------------------------------------------------------------- work, order and memory
def test_nothing_is_remembered_of_a_budget_that_ran_out():
    from anygeometry.plane_nurbs import PlaneNurbsNotCertified
    model, made, _joint = sheet_and_wall(faces='ac')
    memory = {}
    small, full = Work(1), Work()
    small.memory = full.memory = memory
    with intersection_curve_operation():
        with pytest.raises(PlaneNurbsNotCertified):
            shared.face_bounds(model, model.faces[made['a']], small)
        assert shared.face_bounds(model, model.faces[made['a']], full) is not None


def test_the_work_of_an_edge_and_a_face_does_not_depend_on_where_the_loop_starts():
    second, counts = tunnel(), set()
    shapes = sorted((at_crossing(SHEET, second, k) for k in (0, 1)), key=lambda c: ends(SHEET, c)[0][1])
    on = Shared(SHEET)
    (a, b), (d, c) = places = [ends(SHEET, shape) for shape in shapes]
    first, last = (on.curve(shape.for_support(SHEET), *place) for shape, place in zip(shapes, places))
    loop = [first, *on.chain(b, c), back(last), *on.chain(d, a)]
    edge = Builder(second, on.model).chain((.3, .25), (.7, .25))[0][0]
    for start in 0, 2:
        work = Work()
        assert edge_face(on.model, edge, on.face(loop[start:]+loop[:start]), TOL, work) is None
        counts.add((work.boxes, work.subdivisions))
    assert len(counts) == 1


def test_two_curves_with_opposite_owners_cost_the_same_in_any_order():
    """Between y = 1/4 and 3/4, a strip of the sheet and the tunnel's floor share both curves. The order in which they are
    remembered is free, and so are their numbers in the model."""
    second = tunnel()
    both = [next(c for c in (at_crossing(*pair, k) for k in (0, 1)) if (ends(SHEET, c)[0][1] < .5) is low)
            for pair, low in (((SHEET, second), True), ((second, SHEET), False))]
    counts = set()
    for shapes in both, both[::-1]:
        model, faces, runs = GeometryModel(), [], []
        for surface in SHEET, second:
            on = Shared(surface, model)
            places = [ends(surface, shape) for shape in shapes]
            if not runs:
                runs = [on.curve(shape.for_support(surface), *place)[0] for shape, place in zip(shapes, places)]
            uses = [(run, model.edges[run].start == on.vertex(place[0])) for run, place in zip(runs, places)]
            (a, b), (d, c) = places
            faces.append(on.face([uses[0], *on.chain(b, c), back(uses[1]), *on.chain(d, a)]))
        for order in runs, runs[::-1]:
            work = Work()
            work.memory = {}
            with intersection_curve_operation():
                for run in order:
                    shared.shared_curve(model, run, work.memory)
                assert shell_faces(model, *faces, TOL, work) is True
            counts.add((work.boxes, work.subdivisions))
    assert len(counts) == 1


def test_the_verdict_and_the_work_do_not_depend_on_what_was_remembered():
    model, made, _joint = sheet_and_wall()
    pairs = [(made[a], made[b]) for a in 'ab' for b in 'cd']+[(made['a'], made['b']), (made['c'], made['d'])]
    memory, counts = {}, []
    for order in pairs, pairs[::-1]:
        for pair in order:
            fresh, warm = Work(), Work()
            fresh.memory, warm.memory = {}, memory
            assert [shell_faces(model, *pair, TOL, work) for work in (fresh, warm)] == [True, True]
            counts.append((fresh.boxes, fresh.subdivisions) == (warm.boxes, warm.subdivisions))
    assert all(counts)


def test_the_parallel_audit_gives_the_same_report(monkeypatch):
    """Also when the workers meet the curve in different pairs: blocks of 5 pairs."""
    from anygeometry import audit_parallel
    from anygeometry.audit_parallel import strict_audit_parallel
    monkeypatch.setattr(audit_parallel, '_BLOCK', 5)
    model, _made, _joint = sheet_and_wall(faces='ac')
    serial = strict_audit(model)
    parallel = strict_audit_parallel(model, workers=2, min_candidates=1)
    parallel = getattr(parallel, 'report', parallel)
    assert serial.clean and parallel.clean
    first, second = ({k: v for k, v in report.to_dict().items() if k not in ('checksum', 'report_id')} for report in (serial, parallel))
    assert first == second


def test_a_budget_that_runs_out_refuses():
    model, made, _joint = sheet_and_wall()
    full = Work()
    assert shell_faces(model, made['a'], made['c'], TOL, full)
    for share in (0, .3, .9):
        assert shell_faces(model, made['a'], made['c'], TOL, Work(max_boxes=int(share*full.boxes))) is None
    assert shell_faces(model, made['a'], made['c'], TOL, Work(max_boxes=full.boxes))


# --------------------------------------------------------------------------------------- random surfaces against own samples
def polynomial(points):
    points = np.array(points, float)
    a, b = points.shape[0]-1, points.shape[1]-1

    def basis(n, t):
        return np.array([math.comb(n, i)*t**i*(1-t)**(n-i) for i in range(n+1)])
    return lambda u, v: np.einsum('ik,jk,ijc->kc', basis(a, u), basis(b, v), points)


@pytest.mark.parametrize('seed', range(8))
def test_points_closer_than_the_tolerance_are_within_the_certified_distance_of_the_curve(seed):
    """z = f(x, y) and y = g(x, z). Where they cross at an angle a, points of the one that are 1 tolerance from the other are
    up to 1 / sin(a) tolerances from the curve, to the first order in the tolerance: that is measured with own formulas at 400
    points of the curve."""
    random = np.random.default_rng(seed)
    lean = random.uniform(-.8, .8)
    f = [[(i/2, j/2, .3*random.normal()) for j in range(3)] for i in range(3)]
    g = [[(i/2, .5+lean*(k-1)/2+.15*random.normal(), float(k-1)) for k in range(3)] for i in range(3)]
    surfaces = [NurbsSurface(2, 2, knots(2), knots(2), tuple(tuple(map(tuple, row)) for row in net)) for net in (f, g)]
    shape = curve(*surfaces)
    assert shared.is_shared(shape)
    tolerance, work = 1e-6, Work(200000, 32)
    work.memory = {}
    with intersection_curve_operation(), _charging(work):
        bound = shared._surfaces_meet(shared._Joint([shared.Proof(shape)]), (((0., 1.), (0., 1.)),)*2, tolerance,
                                      list(map(_Cells, surfaces)), work)
    x, y, z = np.asarray(shape.evaluate(np.linspace(.01, .99, 400))).T
    one, two = (polynomial(net) for net in (f, g))
    assert abs(one(x, y)[:, 2]-z).max() < 1e-9 and abs(two(x, (z+1)/2)[:, 1]-y).max() < 1e-9
    h = 1e-6
    fx, fy = (((one(x+h*a, y+h*b)-one(x-h*a, y-h*b))/2/h)[:, 2] for a, b in ((1, 0), (0, 1)))
    gx, gz = (((two(x+h*a, (z+h*b+1)/2)-two(x-h*a, (z-h*b+1)/2))/2/h)[:, 1] for a, b in ((1, 0), (0, 1)))
    ones = np.ones(400)
    first, second = (n/np.linalg.norm(n, axis=1)[:, None] for n in (np.stack([-fx, -fy, ones], 1), np.stack([-gx, ones, -gz], 1)))
    angle = np.arcsin(np.clip(np.linalg.norm(np.cross(first, second), axis=1), 0, 1))
    far = (1/np.sin(angle)).max()
    if far > 7.5:
        assert bound is None
    else:
        assert bound is None and far > 3 or far <= bound+1e-6 and bound <= 8


def test_the_work_of_an_ordinary_model_is_as_before():
    """A bow and a deck with a section edge: the counts of the report before the shared curves were added."""
    from test_section_audit import bow_and_deck
    built = bow_and_deck()
    metrics = strict_audit(built[0] if isinstance(built, tuple) else built).metrics
    assert (metrics.boxes_examined, metrics.subdivisions) == (950, 68)
