"""The seam policy ``"shared_vertex"``: a beam's contact that is the end of a trace by a common source vertex starts no
seam, and the face keeps a vertex at every contact and corner (or gets the baseline seams).

The column stands on a flat plate, made of strips whose shared side edges are the stiffeners' lines, as at the heave plate
of the public tripod. The cases named R1 to R3 are the counterexamples of three reviews of an earlier rule by distance."""
import math
import os
import pickle
from contextlib import suppress
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import EllipticArc, GeometryError, GeometryModel, apply_intersections, plan_intersections
from anygeometry import material_arrangement as ma
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.intersection_reuse import IntersectionReuse
from anygeometry.material_arrangement import ArrangementPath, ArrangementPoint, MaterialDomain, arrange_material
from anygeometry.runtime_diagnostics import collect_runtime_diagnostics
from anygeometry.surfaces import Cylinder, Plane

SHARED = IntersectionBatchPolicy(seam_policy="shared_vertex")


@pytest.fixture(autouse=True)
def _no_environment(monkeypatch):
    for name in [name for name in os.environ if name.startswith("ANYGEOMETRY_")]:
        monkeypatch.delenv(name)


def column(webs=4, turn=0.3, loose=()):
    """A plate and a column of ``webs`` strips on it with a member on every joint; ``loose``: places of posts that stand
    on the plate alone. The model is turned by ``turn``, so that the two calculations of a joint differ by rounding."""
    def at(p):
        c, s = math.cos(turn), math.sin(turn)
        return c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]
    g, R, H = GeometryModel(), 6., 8.
    angles = [2 * math.pi * k / webs for k in range(webs)]
    rings = [[g.add_point(*at((R * math.cos(a), R * math.sin(a), z))) for a in angles] for z in (0., H)]
    arcs = [[g.add_curve(ring[k], ring[(k + 1) % webs], EllipticArc((0., 0., z), at((R, 0., 0.)), at((0., R, 0.)),
                                                                angles[k], 2 * math.pi / webs)) for k in range(webs)]
            for ring, z in zip(rings, (0., H))]
    lines = [g.add_line(a, b) for a, b in zip(*rings)]
    support = dict(origin=(0., 0., -5.), axis=(0., 0., 1.), radial_direction=at((1., 0., 0.)), radius=R, height=H + 10.,
                   sweep_angle=2 * math.pi)
    faces = [g.add_face((arcs[0][k], lines[(k + 1) % webs], arcs[1][k], lines[k]), corners=(0, 1, 2, 3),
                        surface=Cylinder(**support, start_angle=(0. if k < webs // 2 else math.pi) - math.pi / webs))
             for k in range(webs)]
    corners = [g.add_point(*at((x, y, 0.))) for x, y in ((-11., -10.), (11., -10.), (11., 10.), (-11., 10.))]
    plate = g.add_face([g.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)],
                       surface=Plane(at((-11., -10., 0.)), at((22., 0., 0.)), at((0., 20., 0.))))
    posts = [g.add_line(g.add_point(*at((x, y, 0.))), g.add_point(*at((x, y, 3.)))) for x, y in loose]
    members = [g.add_member([line]) for line in (*lines, *posts)]
    return g, plate, [*(("face", face) for face in (*faces, plate)), *(("member", member) for member in members)]


def on(plan, face):
    return next(item for item in plan.arrangements if item.face_id == face)


def seams(arrangement):
    return sum(path.decomposition for path in arrangement.paths)


def farthest(domain_corners, arrangement, points):
    """The largest distance from a wanted place to the nearest evaluated end of a cell edge."""
    used = {index for cell in arrangement.cells for loop in (cell.outer, *cell.holes) for index, _ in loop}
    ends = np.array([arrangement.paths[index].curve.evaluate(t) for index in used for t in (0., 1.)])
    return max(float(np.min(np.linalg.norm(ends - np.asarray(p), axis=1))) for p in (*points, *domain_corners))


# ------------------------------------------------------------------------------------------------------- whole plans

@pytest.mark.parametrize("turn", (0., 0.3, 2 * math.pi / 3))
def test_a_stiffened_column_cuts_its_plate_only_along_the_section(turn):
    model, plate, operands = column(12, turn)
    before = plan_intersections(model, operands, policy=IntersectionBatchPolicy())
    plan = plan_intersections(model, operands, policy=SHARED)
    assert seams(on(before, plate)) > 0                         # baseline: two seams at every stiffener
    assert seams(on(plan, plate)) == 0 and len(on(plan, plate).cells) == 2
    assert plan.contacts == before.contacts                     # the same contacts, at the same places
    places = [contact.position for contact in plan.contacts if contact.face_id == plate]
    assert len(places) == 12 and farthest((), on(plan, plate), places) <= 1e-12
    apply_intersections(model, plan, policy=SHARED)
    assert len(model.faces) == 14   # 12 strips, the plate inside and outside the column


def test_a_post_on_the_plate_alone_keeps_its_seams():
    model, plate, operands = column(loose=((1., .5),))
    plan = plan_intersections(model, operands, policy=SHARED)
    assert seams(on(plan, plate)) > 0
    assert farthest((), on(plan, plate), [c.position for c in plan.contacts if c.face_id == plate]) <= 1e-9
    assert seams(on(plan, plate)) < seams(on(plan_intersections(model, operands, policy=IntersectionBatchPolicy()), plate))


def test_the_default_plan_and_its_bytes_do_not_know_the_policy():
    model, plate, operands = column()
    with collect_runtime_diagnostics() as counters:
        plan = plan_intersections(model, operands, policy=IntersectionBatchPolicy())
    assert not any(key.startswith("shared_vertex") for key in counters)
    assert b"shared_vertex" not in pickle.dumps(plan)
    assert type(plan) is not type(plan_intersections(model, operands, policy=SHARED))


def test_the_plan_names_its_policy_and_is_refused_under_another():
    model, _plate, operands = column()
    plan = plan_intersections(model, operands, policy=SHARED)
    assert (plan.seam_policy, plan.seam_policy_version, plan.planning_mode) == (
        "shared_vertex", "seam-shared-vertex-1", "exact")
    for other in (IntersectionBatchPolicy(), IntersectionBatchPolicy(seam_policy="ring_split")):
        with pytest.raises(GeometryError, match="seam"):
            apply_intersections(model, plan, policy=other)


def test_a_store_keeps_the_two_layouts_apart():
    model, plate, operands = column()
    store = IntersectionReuse()
    plans = [plan_intersections(model, operands, policy=policy, reuse=store)
             for policy in (IntersectionBatchPolicy(), SHARED, IntersectionBatchPolicy(), SHARED)]
    for policy, plan in zip((IntersectionBatchPolicy(), SHARED) * 2, plans):
        assert plan.content_checksum == plan_intersections(model, operands, policy=policy).content_checksum
    assert seams(on(plans[3], plate)) == 0 < seams(on(plans[2], plate))


@pytest.mark.parametrize("switch", ("ANYGEOMETRY_PLANNING_THREADS", "ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING"))
def test_a_parallel_switch_gives_the_same_plan(monkeypatch, switch):
    model, _plate, operands = column()
    plan = plan_intersections(model, operands, policy=SHARED)
    monkeypatch.setenv(switch, "1")
    assert plan_intersections(model, operands, policy=SHARED).content_checksum == plan.content_checksum


def test_the_survey_answers_like_the_plan():
    from anygeometry.intersection_survey import survey_intersections
    model, _plate, operands = column()
    assert not survey_intersections(model, operands, policy=SHARED).refused


def test_a_budget_keeps_the_baseline_seams():
    """R3-4: the attempt never spends a caller's budget."""
    model, plate, operands = column()
    policy = {"max_predicates": 10 ** 9}
    plan = plan_intersections(model, operands, policy=IntersectionBatchPolicy(seam_policy="shared_vertex", **policy))
    plain = plan_intersections(model, operands, policy=IntersectionBatchPolicy(**policy))
    assert pickle.dumps(on(plan, plate)) == pickle.dumps(on(plain, plate))


# --------------------------------------------------------------------------------------------------- the check, by face

def face(half=10., corners=None, axes=((1., 0., 0.), (0., 1., 0.))):
    corners = corners or ((-half, -half), (half, -half), (half, half), (-half, half))
    world = [(float(x), float(y), 0.) for x, y in corners]
    return MaterialDomain(7, Plane((0., 0., 0.), *axes), (tuple(
        ArrangementPath(LinePath(a, b), source_edge=k + 1) for k, (a, b) in enumerate(zip(world, world[1:] + world[:1]))),))


def line(a, b):
    return ArrangementPath(LinePath((*map(float, a), 0.), (*map(float, b), 0.)), owners=(2,))


def arc(rx, ry, start, sweep):
    return ArrangementPath(EllipticArc((0., 0., 0.), (float(rx), 0., 0.), (0., float(ry), 0.), start, sweep), owners=(2,))


def compare(domain, traces, places, tolerance, chosen, counter, area_tolerance=None):
    """The baseline layout and the one with ``chosen`` left out; ``counter`` is what the attempt must have recorded."""
    points = [ArrangementPoint((*map(float, place), 0.)) for place in places]
    options = dict(tolerance=tolerance, points=points, area_tolerance=area_tolerance)
    plain = arrange_material(domain, traces, **options)
    with collect_runtime_diagnostics() as counters:
        made = arrange_material(domain, traces, trace_vertices=chosen, **options)
    seen = {key: value for key, value in counters.items() if key.startswith("shared_vertex") and value}
    assert seen == {f"shared_vertex_{counter}": 1}
    wanted = [point.position for point in points]
    wanted += [tuple(path.curve.start) for path in domain.boundaries[0]]
    if counter != "accepted":
        assert pickle.dumps(made) == pickle.dumps(plain)        # the baseline layout, bit for bit
    used = {index for cell in made.cells for loop in (cell.outer, *cell.holes) for index, _ in loop}
    ends = [tuple(map(float, made.paths[index].curve.evaluate(t))) for index in used for t in (0., 1.)]
    for place in wanted:
        assert min(sum((Fraction(a) - Fraction(b)) ** 2 for a, b in zip(place, end)) for end in ends) <= Fraction(tolerance) ** 2
    return made


@pytest.mark.parametrize("more", ((), ((6., 0.), (10., 0.))))
def test_r1_3_and_r2_3_a_full_circle_keeps_the_cut_it_needs(more):
    traces = [arc(6, 6, 0., 2 * math.pi), *([line(*more)] if more else [])]
    made = compare(face(), traces, [(6, 0)], 1e-9, (0,), "accepted")
    assert seams(made) > 0


def test_a_contact_beside_a_full_circle_elsewhere_is_still_left_out():
    traces = [arc(3, 3, 0., 2 * math.pi), line((-10, 6), (0, 6)), line((0, 6), (10, 6))]
    with pytest.raises(GeometryError):
        arrange_material(face(), traces, tolerance=1e-9)        # the circle alone has nothing that cuts it
    points = [ArrangementPoint((0., 6., 0.)), ArrangementPoint((3., 0., 0.))]
    made = arrange_material(face(), traces, tolerance=1e-9, points=points, trace_vertices=(0, 1))
    assert 0 < seams(made) < seams(arrange_material(face(), traces, tolerance=1e-9, points=points))


@pytest.mark.parametrize("ellipse", (False, True))
def test_r2_1_and_r3_2_an_end_that_merges_into_another_vertex(ellipse):
    traces = [line((-10, 5), (0, 0)), line((8e-5, 0), (10, 5)), *([arc(10, 6, math.pi, math.pi)] if ellipse else [])]
    compare(face(), traces, [(1.4e-4, -6e-5)], 1e-4, (0,), "vertex_lost", 2e-3 if ellipse else None)


def test_r3_1_another_contact_keeps_its_vertex():
    domain = face(corners=((-10, -10), (10, -10), (10, 10), (8e-5, 10), (-10, 10)),
                  axes=((12 / 13, 5 / 13, 0.), (-5 / 13, 12 / 13, 0.)))
    q = (0., 9.99992)
    s = (q[0] - 60 / 13, q[1] - 25 / 13)
    compare(domain, [line((-10, s[1]), s), line(s, (10, s[1]))], [q, s], 1e-4, (1,), "vertex_lost")


def test_r3_3_an_end_that_moves_when_it_is_evaluated():
    traces = [line((-1e9, 0), (1e-8, 0)), line((1e9, 0), (1e-8, 0))]
    compare(face(1e9), traces, [(1e-8, 0)], 1e-9, (0,), "vertex_lost")


def test_r1_2_a_projected_point_on_a_line_is_checked_too():
    compare(face(), [line((-10, 0), (10, 0))], [(0, 0), (8e-5, 8e-5)], 1e-4, (0, 1), "vertex_lost")


def test_r2_4_the_ring_split_seams_are_not_combined():
    with pytest.raises(GeometryError, match="trace_vertices"):
        arrange_material(face(), [line((-10, 0), (10, 0))], tolerance=1e-9, seam_policy="ring_split", trace_vertices=(0,),
                         points=[ArrangementPoint((0., 0., 0.))])


@pytest.mark.parametrize("error", (TimeoutError("deadline reached"), GeometryError("the caller's own")))
@pytest.mark.parametrize("call", (1, 5, 20))
def test_r3_5_an_exception_of_the_caller_always_passes(error, call):
    calls = []

    def poll():
        calls.append(1)
        if len(calls) == call:
            raise error
        return False
    with pytest.raises(type(error)) as caught:
        arrange_material(face(), [line((-10, 0), (0, 0)), line((0, 0), (10, 0))], tolerance=1e-9, trace_vertices=(0,),
                         points=[ArrangementPoint((0., 0., 0.))], cancellation_check=poll)
    assert caught.value is error and len(calls) == call


def test_a_cancellation_in_any_poll_ends_the_call():
    def run(stop):
        calls = []
        try:
            arrange_material(face(), [line((-10, 0), (0, 0)), line((0, 0), (10, 0))], tolerance=1e-9, trace_vertices=(0,),
                             points=[ArrangementPoint((0., 0., 0.))], cancellation_check=lambda: (calls.append(1), len(calls) == stop)[1])
        except GeometryError as refusal:
            return str(refusal), len(calls)
        return None, len(calls)
    _, total = run(0)
    assert total > 5
    for stop in range(1, total + 1):
        assert run(stop) == ("intersection arrangement cancelled", stop)


def test_points_may_be_a_one_shot_iterable():
    places = [ArrangementPoint((0., 0., 0.))]
    traces = [line((-10, 0), (0, 0)), line((0, 0), (10, 0))]
    made = [arrange_material(face(), traces, tolerance=1e-9, points=points, trace_vertices=(0,)) for points in (places, iter(places))]
    assert pickle.dumps(made[0]) == pickle.dumps(made[1]) and seams(made[0]) == 0


def test_without_chosen_points_nothing_is_tried():
    with collect_runtime_diagnostics() as counters:
        ma.arrange_material(face(), [line((-10, 0), (10, 0))], tolerance=1e-9, points=[ArrangementPoint((2., 3., 0.))])
    assert not any(key.startswith("shared_vertex") for key in counters)


# ------------------------------------------------------------------------------------- found in the review of the first version

def with_a_second_plate():
    """A column, and beside it a plate with a post that stands on it alone."""
    model, plate, operands = column(turn=0.)
    corners = [model.add_point(x, y, 0.) for x, y in ((30., -2.), (34., -2.), (34., 2.), (30., 2.))]
    other = model.add_face([model.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)],
                           surface=Plane((30., -2., 0.), (4., 0., 0.), (0., 4., 0.)))
    post = model.add_member([model.add_line(model.add_point(32., 0., 0.), model.add_point(32., 0., 3.))])
    return model, (plate, other), [*operands, ("face", other), ("member", post)]


@pytest.mark.parametrize("backwards", (False, True))
def test_steps_shared_beforehand_are_those_of_the_plan(backwards):
    from anygeometry import share_intersection_steps
    model, plates, operands = with_a_second_plate()
    fresh, store = plan_intersections(model, operands, policy=SHARED), IntersectionReuse()
    for stage in ("crossings", "arrangements"):
        share_intersection_steps(model, operands, policy=SHARED, reuse=store, stage=stage,
                                 share=lambda costs: list(costs)[::-1] if backwards else list(costs))
    plan = plan_intersections(model, operands, policy=SHARED, reuse=store)
    assert plan.content_checksum == fresh.content_checksum and store.report.arrangement.calculated == 0
    assert seams(on(plan, plates[0])) == 0 < seams(on(plan, plates[1]))


def test_another_beam_at_the_same_place_keeps_its_own_seams():
    """Its end is a vertex of its own, so it is not the end of the section by identity."""
    model, plate, operands = column(turn=0.)
    own = model.add_member([model.add_line(model.add_point(6., 0., 0.), model.add_point(7., 0., 3.))])
    assert seams(on(plan_intersections(model, operands, policy=SHARED), plate)) == 0
    assert seams(on(plan_intersections(model, [*operands, ("member", own)], policy=SHARED), plate)) > 0


def test_a_stored_corner_beside_its_curves_is_checked_where_it_is_stored():
    model, plate, operands = column(turn=0.)
    operands.remove(("face", plate))
    places = [(10. + 5e-9, 0., 0.), (0., 10., 0.), (-10., 0., 0.), (0., -10., 0.)]
    points = [model.add_point(*place) for place in places]
    edges = []
    for k in range(4):
        a, b = (np.round(np.array(places[j % 4])) for j in (k, k + 1))
        c = .3 * (a + b)
        edges.append(model.add_curve(points[k], points[(k + 1) % 4], EllipticArc(tuple(c), tuple(a - c), tuple(b - c), 0., math.pi / 2)))
    plate = model.add_face(edges, corners=(0, 1, 2, 3), surface=Plane((-10., -10., 0.), (20., 0., 0.), (0., 20., 0.)))
    operands.append(("face", plate))
    plans = [plan_intersections(model, operands, policy=policy) for policy in (IntersectionBatchPolicy(), SHARED)]
    assert pickle.dumps(on(plans[0], plate)) == pickle.dumps(on(plans[1], plate)) and seams(on(plans[1], plate)) > 0


def test_a_member_that_comes_back_to_the_place_with_another_vertex_keeps_its_seams():
    model, plate, operands = column(turn=0.)
    first = next(member for kind, member in operands if kind == "member" and np.allclose(
        model.vertex_position(model.edges[model.member_edge_uses[model.members[member].edge_use_ids[0]].edge_id].start), (6., 0., 0.)))
    line = model.member_edge_uses[model.members[first].edge_use_ids[0]].edge_id
    a, b, c = (model.add_point(*place) for place in ((8., 1., 11.), (8., -1., 4.), (6., 0., 0.)))
    whole = model.add_member([line, model.add_line(model.edges[line].end, a), model.add_line(a, b), model.add_line(b, c)])
    operands = [("member", whole) if item == ("member", first) else item for item in operands]
    plans = [plan_intersections(model, operands, policy=policy) for policy in (IntersectionBatchPolicy(), SHARED)]
    places = [contact.position for contact in plans[1].contacts if contact.face_id == plate]
    assert sum(np.allclose(place, (6., 0., 0.)) for place in places) == 2
    assert 0 < seams(on(plans[1], plate)) < seams(on(plans[0], plate))


def test_an_answer_of_the_poll_that_raises_is_the_callers_too():
    class Answer:
        def __bool__(self):
            raise GeometryError("no truth")
    answers = [Answer()]
    with pytest.raises(GeometryError, match="no truth"):
        arrange_material(face(), [line((-10, 0), (10, 0))], tolerance=1e-9, trace_vertices=(0,),
                         points=[ArrangementPoint((0., 0., 0.))], cancellation_check=lambda: answers.pop() if answers else False)


def two_walls(x):
    """A plate and two walls on it that meet in a line at ``(x, 0.3)``: the vertex at its foot is where their traces meet."""
    g = GeometryModel()
    low = [g.add_point(at, .3, 0.) for at in (-4., x, 4.)]
    high = [g.add_point(at, .3, 3.) for at in (-4., x, 4.)]
    posts = [g.add_line(a, b) for a, b in zip(low, high)]
    walls = [g.add_face([g.add_line(low[k], low[k + 1]), posts[k + 1], g.add_line(high[k + 1], high[k]), posts[k]])
             for k in (0, 1)]
    corners = [g.add_point(*place, 0.) for place in ((-4., -4.), (4., -4.), (4., 4.), (-4., 4.))]
    plate = g.add_face([g.add_line(corners[k], corners[(k + 1) % 4]) for k in range(4)])
    return g, plate, low[1], [("face", item) for item in (*walls, plate)]


@pytest.mark.parametrize("backwards", (False, True))
def test_the_direction_of_a_beam_does_not_matter(backwards):
    model, plate, foot, operands = two_walls(.2)
    ends = (model.add_point(2., 2., 2.), foot)
    beam = model.add_member([model.add_line(*(ends[::-1] if backwards else ends))])
    plan = plan_intersections(model, [*operands, ("member", beam)], policy=SHARED)
    assert len(plan.contacts) >= 1 and seams(on(plan, plate)) == 0


def test_a_beam_that_passes_the_vertex_inside_its_length_keeps_its_seams():
    model, plate, foot, operands = two_walls(.25)
    arc = EllipticArc((-.75, .3, 0.), (1., 0., 0.), (0., 1., 1.), -2. ** -28, .5)
    beam = model.add_member([model.add_curve(foot, model.add_point(*arc.evaluate(1.)), arc)])
    plan = plan_intersections(model, [*operands, ("member", beam)], policy=SHARED)
    contact = next(contact for contact in plan.contacts if contact.face_id == plate)
    assert contact.position == tuple(model.vertex_position(foot)) and contact.member_parameters[0][1] > 0.
    assert seams(on(plan, plate)) > 0


def test_r4_1_a_vertex_at_the_very_limit_does_not_count():
    """The application divides the shared edges once more, which moves an evaluated end by rounding: here from the limit past it."""
    model, plate, operands = column(webs=4, turn=.3)
    lines = [model.member_edge_uses[model.members[item].edge_use_ids[0]].edge_id for kind, item in operands if kind == "member"]
    foot = model.edges[lines[1]].start
    x, y, _ = map(float, model.vertex_position(foot))
    bow = EllipticArc((x - 1e-9 + .125, y, 0.), (-.125, 0., 0.), (0., 0., 1.), 0., .5)
    members = [item for item in operands if item[0] == "member"]
    operands = [item for item in operands if item != members[1]]
    operands.append(("member", model.add_member([model.add_curve(foot, model.add_point(*bow.evaluate(1.)), bow)])))
    c, s = math.cos(.42), math.sin(.42)
    operands.append(("member", model.add_member([model.add_line(model.add_point(5 * c, 5 * s, 3.), model.add_point(7 * c, 7 * s, 3.))])))
    try:
        plan = plan_intersections(model, operands, policy=SHARED)
    except GeometryError:
        return                                      # as the baseline does
    places = [contact.position for contact in plan.contacts if contact.face_id == plate]
    used = {index for cell in on(plan, plate).cells for loop in (cell.outer, *cell.holes) for index, _ in loop}
    ends = [tuple(map(float, on(plan, plate).paths[index].curve.evaluate(t))) for index in used for t in (0., 1.)]
    for place in places:
        near = [end for end in ends if math.dist(place, end) < 1e-7]
        assert near and all(sum((Fraction(a) - Fraction(b)) ** 2 for a, b in zip(place, end)) <= Fraction(1e-9) ** 2 for end in near)


def test_r4_3_a_poll_that_removes_the_plate_is_refused_as_a_changed_model():
    model, plate, foot, operands = two_walls(.2)
    beam = model.add_member([model.add_line(foot, model.add_point(2., 2., 2.))])
    from anygeometry import shared_vertex_seams as module
    real, left = module._ended_at, [1]

    def ended(traces, edges, tolerance, check):
        def remove():
            if left:
                left.pop()
                model.remove_face(plate)
            return check()
        return real(traces, edges, tolerance, remove)
    module._ended_at = ended
    try:
        with pytest.raises(GeometryError):
            plan_intersections(model, [*operands, ("member", beam)], policy=SHARED)
    finally:
        module._ended_at = real
    assert not left


def test_r5_a_large_face_with_a_tiny_tolerance_keeps_room_for_rounding():
    """100 m from the origin a rounding is 1.4e-14: what is 9.6e-13 off now can be more than 1e-12 off after a cell is split."""
    compare(face(100.), [line((-100, 0), (90, 0)), line((90, 0), (100, 0))], [(90., 9.6e-13)], 1e-12, (0,), "vertex_lost")
    compare(face(100.), [line((-100, 0), (90, 0)), line((90, 0), (100, 0))], [(90., 5e-13)], 1e-12, (0,), "accepted")


def test_r6_the_room_for_rounding_counts_the_radius_of_an_arc():
    """A plate of a few metres with a rim of 100 m radius: the rim's ends are rounded as at 100 m."""
    rim = EllipticArc((14.19585200095077, 98.98726072564642, 0.), (100., 0., 0.), (0., 100., 0.), 4.569949287369965, 0.028834874949981253)
    a, b = (tuple(map(float, rim.evaluate(t))) for t in (0., 1.))
    c, d = ((x, y + 3., 0.) for x, y, _ in (b, a))
    domain = MaterialDomain(7, Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), (tuple(
        ArrangementPath(curve, source_edge=k + 1) for k, curve in enumerate((rim, LinePath(b, c), LinePath(c, d), LinePath(d, a)))),))
    middle = tuple((p + q) / 2 + shift for p, q, shift in zip(a, b, (0., 1.5, 0.)))
    left, right = ((x, y + 1.5) for x, y, _ in (a, b))
    traces = [line(left, middle[:2]), line(middle[:2], right)]
    for off, counter in ((9.5e-13, "vertex_lost"), (3e-13, "accepted")):
        with collect_runtime_diagnostics() as counters, suppress(GeometryError):    # of the baseline, which is not asked here
            arrange_material(domain, traces, tolerance=1e-12, area_tolerance=1e-12, points=[ArrangementPoint(middle)],
                             trace_vertices=(0,), corners=((b[0] + off, b[1], 0.),))
        assert counters.get(f"shared_vertex_{counter}") == 1


def test_r7_1_the_ends_are_checked_as_they_are_after_a_cell_is_split():
    """A rim that starts at 125668 rad: cut at its middle, as a cell of two edges is, its end moves by 1.5e-9 m."""
    rim = EllipticArc((14., 99., 0.), (100., 0., 0.), (0., 100., 0.), 125668.27614359173, 0.0272)
    g = GeometryModel()
    a, b = (tuple(map(float, rim.evaluate(t))) for t in (0., 1.))
    low = [g.add_point(*place) for place in (a, b, (b[0], b[1] + 3., 0.), (a[0], a[1] + 3., 0.))]
    plate = g.add_face([g.add_curve(low[0], low[1], rim), *(g.add_line(low[k], low[(k + 1) % 4]) for k in (1, 2, 3))],
                       surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))

    def wall(*places):
        feet, tops = ([g.add_point(x, y, z) for x, y, _ in places] for z in (0., 2.))
        posts = [g.add_line(*ends) for ends in zip(feet, tops)]
        return feet, [g.add_face([g.add_line(feet[k], feet[k + 1]), posts[k + 1], g.add_line(tops[k + 1], tops[k]), posts[k]])
                      for k in range(len(places) - 1)]
    p, q = ((x, y + 1.5, 0.) for x, y, _ in (a, b))
    split = tuple(s + 5 / 16 * (t - s) for s, t in zip(p, q))
    chord, (feet, pair) = wall(a, b)[1], wall(p, split, q)
    beam = g.add_member([g.add_line(feet[1], g.add_point(split[0] + .2, split[1] + .4, 2.))])
    operands = [*(("face", item) for item in (plate, *chord, *pair)), ("member", beam)]
    plans = [plan_intersections(g, operands, policy=policy) for policy in (IntersectionBatchPolicy(), SHARED)]
    # The plate keeps its baseline seams. (With these too, main's own cut of the rim moves that end.)
    assert pickle.dumps(on(plans[0], plate)) == pickle.dumps(on(plans[1], plate)) and seams(on(plans[1], plate)) > 0


@pytest.mark.parametrize("answer", (GeometryError("the caller's own"), True))
def test_r7_2_what_the_caller_says_during_the_snap_fallback_is_kept(monkeypatch, answer):
    """The fallback reads an error of the poll as its own refusal."""
    from test_arrangement_snap_fallback import _fixture
    monkeypatch.setattr(ma, "_SEAM_RETRY_ENABLED", False)
    domain, traces, tolerance, area_tolerance = _fixture()
    said = []

    def check():
        if not said and counters_now().get("arrangement_snap_fallback_attempts"):
            said.append(answer)
            if answer is True:
                return True
            raise answer
        return False
    with collect_runtime_diagnostics() as counters:
        def counters_now():
            return counters
        with pytest.raises(GeometryError) as caught:
            arrange_material(domain, traces, tolerance=tolerance, area_tolerance=area_tolerance, trace_vertices=(0,),
                             points=[ArrangementPoint(tuple(map(float, traces[0].curve.evaluate(1.))))], cancellation_check=check)
    if said:
        assert caught.value is answer or answer is True and str(caught.value).endswith("cancelled")
    else:
        pytest.fail("the fallback was not reached: " + str(caught.value))
