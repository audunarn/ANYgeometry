"""Faces on one NURBS surface that share their edges, planned together with members."""
import gc

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, GeometryError, GeometryModel, IntersectionBatchPolicy,
    apply_intersections, clone_prepared_geometry, has_current_intersection_preparation,
    plan_intersections, query_prepared_material_source_transfer, to_dict)
from anygeometry.joint_edges import declare_joint_edge
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.structural import AttachmentKind
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, Plane
from test_applied_plan_source_lineage import cell_receipt

POLICY = IntersectionBatchPolicy()
KNOTS = (0., 0., 0., 0., 1., 1., 1., 1.)
BOUNDARY = AttachmentKind.MEMBER_ON_FACE_BOUNDARY


def bow(x, y):
    return .05 * (x * x - x * y + .3 * y * y)


def level(x, y):
    return 0.


def surface(height, x0=0.):
    return NurbsSurface(3, 3, KNOTS, KNOTS, tuple(tuple(
        (x0 + 4 * i / 3, 4 * j / 3, float(height(4 * i / 3, 4 * j / 3))) for j in range(4)) for i in range(4)))


class Panel:
    """Faces that are rectangles of one 4 x 4 m surface, with each edge and vertex stored once."""

    def __init__(self, height, *rectangles, sheet=True, model=None, x0=0.):
        self.model = GeometryModel() if model is None else model
        self.support = height if isinstance(height, NurbsSurface) else surface(height, x0)
        self.points, self.edges = {}, {}
        self.faces = [self.face(*rectangle) for rectangle in rectangles]
        if sheet:
            self.model.add_sheet(tuple(self.faces))

    def point(self, uv):
        if uv not in self.points:
            self.points[uv] = self.model.add_point(*map(float, self.support.evaluate(*uv)))
        return self.points[uv]

    def edge(self, first, second):
        if (first, second) not in self.edges:
            curve = CurveOnSurface(self.support, NurbsCurve(1, (0., 0., 1., 1.), (first, second)))
            self.edges[first, second] = self.model.add_curve(self.point(first), self.point(second), curve)
        return self.edges[first, second]

    def face(self, low, high, bottom=0., top=1.):
        return self.model.add_face([self.edge((low, bottom), (high, bottom)), self.edge((high, bottom), (high, top)),
                                    self.edge((low, top), (high, top)), self.edge((low, bottom), (low, top))],
                                   surface=self.support)

    def member(self, first, second):
        return self.model.add_member([self.edge(first, second)])

    def line(self, start, end):
        return self.model.add_member([self.model.add_line(self.model.add_point(*start), self.model.add_point(*end))])


def strips(height, *cuts, **options):
    values = (0., *cuts, 1.)
    return Panel(height, *zip(values, values[1:]), **options)


def operands(model):
    return ([model.handle('face', face) for face in sorted(model.faces)]
            + [model.handle('member', member) for member in sorted(model.members)])


def applied(model, policy=POLICY):
    return apply_intersections(model, plan_intersections(model, operands(model), policy=policy), policy=policy)


def attachments(model):
    return sorted((item.kind, item.member_id, str(item.target_kind), item.target_id, item.member_range.start,
                   item.member_range.end, tuple((row.start, row.end) for row in item.target_parameters),
                   item.connection_intent, item.evidence) for item in model.attachments.values())


def undivided(height, first, second):
    """The attachments of the same member on one plate whose own edge it lies on."""
    if first[0] == second[0]:
        low, high = (0., first[0]) if first[0] else (0., 1.)
        panel = Panel(height, (low, high))
    member = panel.member(first, second)
    applied(panel.model)
    return member, panel


def assert_refused(model, message, policy=POLICY):
    before = to_dict(model)
    with pytest.raises(GeometryError, match=message):
        plan_intersections(model, operands(model), policy=policy)
    assert to_dict(model) == before


HEIGHTS = pytest.mark.parametrize('height', (bow, level))


@HEIGHTS
@pytest.mark.parametrize('cuts', ((.5,), (.3, .6)))
def test_a_member_on_a_shared_edge(height, cuts):
    panel = strips(height, *cuts)
    model = panel.model
    first, second = (cuts[0], 0.), (cuts[0], 1.)
    member = panel.member(first, second)
    before = to_dict(model)
    result = applied(model)
    after = to_dict(model)
    assert not result.reused
    assert all(before[name] == after[name] for name in ('vertices', 'edges', 'faces', 'tags'))
    assert all(before['structural'][name] == after['structural'][name] for name in ('sheets', 'face_uses', 'coedges'))
    shared = [panel.edges[(cut, 0.), (cut, 1.)] for cut in cuts]
    assert [handle.id for handle in result.joint_edges] == sorted(shared)
    # What one undivided plate gives for a member on its edge: one attachment, whole edge.
    reference, plate = undivided(height, first, second)
    (row,), (expected,) = attachments(model), attachments(plate.model)
    assert row[1] == member and expected[1] == reference
    assert row[3] == panel.edges[first, second] and expected[3] == plate.edges[first, second]
    assert row[0] == expected[0] == BOUNDARY and (row[2], *row[4:]) == (expected[2], *expected[4:])
    assert has_current_intersection_preparation(model)
    again = applied(model)
    assert again.reused and to_dict(model) == after and again.joint_edges == result.joint_edges


@HEIGHTS
def test_members_on_an_outer_edge_and_two_members(height):
    outer = strips(height, .5)
    member = outer.member((0., 0.), (0., 1.))
    applied(outer.model)
    plate = Panel(height, (0., 1.))
    plate.member((0., 0.), (0., 1.))
    applied(plate.model)
    assert [row[:3] + row[4:] for row in attachments(outer.model)] == [
        row[:3] + row[4:] for row in attachments(plate.model)]
    assert [row[1:4:2] for row in attachments(outer.model)] == [(member, outer.edges[(0., 0.), (0., 1.)])]
    both = strips(height, .5)
    members = both.member((.5, 0.), (.5, 1.)), both.member((0., 0.), (0., 1.))
    applied(both.model)
    assert [(row[0], row[1], row[3]) for row in attachments(both.model)] == [
        (BOUNDARY, members[0], both.edges[(.5, 0.), (.5, 1.)]), (BOUNDARY, members[1], both.edges[(0., 0.), (0., 1.)])]


def test_a_member_off_the_plate():
    panel = strips(bow, .5)
    panel.line((0., 0., 5.), (4., 4., 5.))
    result = applied(panel.model)
    assert result.reused and not panel.model.attachments
    assert [handle.id for handle in result.joint_edges] == [panel.edges[(.5, 0.), (.5, 1.)]]


@HEIGHTS
@pytest.mark.parametrize('place', ('across', 'inside', 'through', 'touching'))
def test_a_member_that_one_undivided_plate_refuses_is_refused(height, place):
    """No new answer for a contact away from the plate's own edges."""
    messages = []
    for cuts in ((), (.5,)):
        panel = strips(height, *cuts)
        middle = tuple(map(float, panel.support.evaluate(.5, .5)))
        if place == 'across':
            panel.member((0., .5), (1., .5))
        elif place == 'inside':
            panel.member((.1, .25), (.4, .75))
        elif place == 'through':
            panel.line((2., 2., -3.), (2., 2., 4.))
        else:
            panel.line(middle, (2., 2., 4.))
        with pytest.raises(GeometryError) as caught:
            plan_intersections(panel.model, operands(panel.model), policy=POLICY)
        messages.append(str(caught.value))
    assert messages[0] == messages[1]
    assert 'two Cylinders' not in messages[1]


@HEIGHTS
def test_separate_sheets_and_no_sheet_are_refused_with_what_is_missing(height):
    for owned, message in ((True, 'between Sheets has no declared joint'), (False, 'requires current Sheet ownership')):
        panel = strips(height, .5, sheet=False)
        if owned:
            for face in panel.faces:
                panel.model.add_sheet((face,))
        assert_refused(panel.model, message)                    # faces alone
        panel.member((.5, 0.), (.5, 1.))
        assert_refused(panel.model, message)


def test_an_imprint_needs_no_sheet_as_for_faces_alone():
    policy = IntersectionBatchPolicy(ConnectionIntent.IMPRINT)
    for member in (False, True):
        panel = strips(bow, .5, sheet=False)
        if member:
            panel.member((.5, 0.), (.5, 1.))
        assert [handle.id for handle in applied(panel.model, policy).joint_edges] == [panel.edges[(.5, 0.), (.5, 1.)]]


def test_separate_sheets_with_a_declared_joint():
    panel = strips(bow, .5, sheet=False)
    model, shared = panel.model, panel.edge((.5, 0.), (.5, 1.))
    for face in panel.faces:
        model.add_sheet((face,))
    declare_joint_edge(model, shared, 1e-6)
    member = panel.member((.5, 0.), (.5, 1.))
    applied(model)
    assert [(row[1], row[3]) for row in attachments(model) if row[0] is BOUNDARY] == [(member, shared)]


@pytest.mark.parametrize('member', (False, True))
def test_faces_that_meet_only_at_a_vertex_are_outside_the_proof(member):
    """Four panels round one point: the two on a diagonal are not decided, with a member as without."""
    half = ((0., .5), (.5, 1.))
    panel = Panel(bow, *((*u, *v) for u in half for v in half))
    if member:
        panel.member((.5, 0.), (.5, .5))
    assert_refused(panel.model, 'overlaps or is outside the proved strict arrangement')


@HEIGHTS
@pytest.mark.parametrize('second', ((.4, 1.), (.25, .75, .25, .75), (0., 1.)))
def test_overlapping_faces_are_refused(height, second):
    panel = Panel(height, (0., .6) if second != (.25, .75, .25, .75) else (0., 1.))
    model = panel.model
    other = Panel(panel.support, second, sheet=False, model=model)
    model.add_sheet(tuple(other.faces))
    panel.member((0., 0.), (0., 1.))
    assert_refused(model, 'overlaps or is outside the proved strict arrangement')


def test_an_edge_stored_twice_is_refused():
    panel = Panel(bow, (0., .5))
    other = Panel(panel.support, (.5, 1.), model=panel.model)
    panel.member((.5, 0.), (.5, 1.))
    assert other.edges[(.5, 0.), (.5, 1.)] != panel.edges[(.5, 0.), (.5, 1.)]
    assert_refused(panel.model, 'different current world vertices')


def dome():
    heights = {(1, 1), (1, 2), (2, 1), (2, 2)}
    return NurbsSurface(3, 3, KNOTS, KNOTS, tuple(tuple(
        (4 * i / 3, 4 * j / 3, 9. if (i, j) in heights else 0.) for j in range(4)) for i in range(4)))


def test_a_face_in_the_bulge_of_a_neighbour_is_not_passed_over():
    """Its boundary is far above the boundary of the faces it overlaps or cuts."""
    panel = strips(dome(), .9)
    panel.member((.9, 0.), (.9, 1.))
    assert not applied(panel.model).reused
    for plane in (False, True):
        panel = strips(dome(), .9)
        model = panel.model
        if plane:
            corners = ((1., 1., 4.), (3., 1., 4.), (3., 3., 4.), (1., 3., 4.))
            model.add_sheet((model.add_plate(model.add_points(corners)),))
        else:
            model.add_sheet(tuple(Panel(panel.support, (.45, .55, .45, .55), sheet=False, model=model).faces))
        panel.member((.9, 0.), (.9, 1.))
        assert_refused(model, 'inside the boundary of a curved' if plane else 'overlaps or is outside')


@pytest.mark.parametrize('as_sheets', (False, True))
def test_a_twisted_plate_in_the_bulge_is_not_passed_over(as_sheets):
    """A bilinear plate has no exact support, so it is no pair of the loop over the faces; the bulge crosses it."""
    model = strips(dome(), .9).model
    points = model.add_points(((1., 1., 4.), (3., 1., 4.), (3., 3., 4.1), (1., 3., 4.)))
    face = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)])
    assert type(model.faces[face].surface).__name__ == 'CoonsSurface'
    model.add_sheet((face,))
    handles = [model.handle('sheet', sheet) for sheet in model.sheets] if as_sheets else operands(model)
    before = to_dict(model)
    with pytest.raises(GeometryError, match='inside the boundary of a curved'):
        plan_intersections(model, handles, policy=POLICY)
    assert to_dict(model) == before


def seam_and(add, height=.5):
    """Two flat strips at z = ``height`` with one more face that ``add`` makes."""
    model = strips(lambda x, y: height, .5).model
    model.add_sheet((add(model),))
    return model


def assert_crossing_refused(model):
    before = to_dict(model)
    for handles in (operands(model), [model.handle('sheet', sheet) for sheet in model.sheets]):
        with pytest.raises(GeometryError, match='inside the boundary of a curved'):
            plan_intersections(model, handles, policy=POLICY)
    assert to_dict(model) == before


@pytest.mark.parametrize('derived', (False, True))
def test_another_nurbs_surface_that_bulges_through_the_strips(derived):
    class Derived(NurbsSurface):
        pass
    kind = Derived if derived else NurbsSurface
    support = kind(2, 2, (0., 0., 0., 1., 1., 1.), (0., 0., 0., 1., 1., 1.), tuple(tuple(
        (i / 2, j / 2, 4. if i == j == 1 else 0.) for j in range(3)) for i in range(3)))
    assert_crossing_refused(seam_and(lambda model: Panel(support, (0., 1.), sheet=False, model=model).faces[0]))


def test_a_twisted_plate_whose_points_lie_just_off_its_own_surface():
    """Its points are 6e-9 above the corners of the surface, within the surface tolerance; the surface crosses."""
    def add(model):
        corners = np.array(((.2, .2, .5 - 4e-9), (.8, .2, .5 - 4e-9), (.8, .8, .5 + 4e-9), (.2, .8, .5 - 4e-9)))
        points = model.add_points(corners + (0., 0., 6e-9))
        edges = [model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
        a, b, c, d = corners
        return model.add_face(edges, surface=CoonsSurface(
            bottom=np.linspace(a, b, 2), right=np.linspace(b, c, 2), top=np.linspace(d, c, 2), left=np.linspace(a, d, 2)))
    assert_crossing_refused(seam_and(add))


def coons_plate(x, wave):
    """A plate with straight edges at z = 0; the sides of its surface run from -wave over +wave to -wave."""
    def add(model):
        corners = np.array(((x, .2, 0.), (x + .6, .2, 0.), (x + .6, .8, 0.), (x, .8, 0.)))
        points = model.add_points(corners)
        edges = [model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
        def side(first, second):
            values = np.linspace(corners[first], corners[second], 3)
            values[:, 2] = (-wave, wave, -wave)
            return values
        return model.add_face(edges, surface=CoonsSurface(
            bottom=side(0, 1), right=side(1, 2), top=side(3, 2), left=side(0, 3)))
    return add


def test_a_nearly_flat_plate_is_measured_by_its_own_surface():
    """All sides are within the surface tolerance of a plane, so it counts as one; its middle is three times as far off."""
    model = seam_and(coons_plate(.2, 9e-9), 25e-9)
    face = max(model.faces)
    assert type(MaterialDomain.from_model(model, face).support) is Plane
    assert model.faces[face].surface.evaluate(.5, .5)[2] > 26e-9
    model.add_member([model.add_line(model.add_point(0., 0., 9.), model.add_point(1., 0., 9.))])
    assert_crossing_refused(model)


@pytest.mark.parametrize('kind', (Cone, Cylinder))
def test_a_cap_with_one_rim_is_measured_by_its_surface(kind):
    """The rim is at z = 1; the surface goes down to z = 0, through the strips."""
    def add(model):
        angles = np.arange(6) * np.pi / 3
        points = model.add_points([(1. + .3 * np.cos(a), 1. + .3 * np.sin(a), 1.) for a in angles])
        edges = [model.add_arc(points[i], points[i + 1], points[(i + 2) % 6]) for i in (0, 2, 4)]
        frame = (1., 1., 0.), (0., 0., 1.), (1., 0., 0.)
        return model.add_face(edges, surface=Cone(*frame, 0., .3, 1.) if kind is Cone else Cylinder(*frame, .3, 1.))
    model = seam_and(add)
    model.add_member([model.add_line(model.add_point(0., 0., 9.), model.add_point(1., 0., 9.))])
    assert_crossing_refused(model)


def test_the_box_of_a_coons_surface_holds_it():
    from anygeometry.batch_intersections import _coons_box
    rng = np.random.default_rng(7)
    for _ in range(20):
        a, b, c, d = rng.uniform(-1., 1., (4, 3))
        def side(first, second, count):
            values = np.linspace(first, second, count)
            values[1:-1] += rng.uniform(-1., 1., (count - 2, 3))
            return values
        near = rng.uniform(-3e-11, 3e-11, (4, 3))         # corners may differ by a rounding
        surface = CoonsSurface(bottom=side(a, b, 5), right=side(b + near[0], c + near[1], 4), top=side(d, c, 3),
                               left=side(a + near[2], d + near[3], 6))
        low, high = _coons_box(surface)
        for u in np.linspace(0., 1., 21):
            for v in np.linspace(0., 1., 21):
                point = surface.evaluate(u, v)
                assert np.all(point >= low - 1e-15) and np.all(point <= high + 1e-15)


def test_a_nearly_flat_plate_beside_the_strips():
    model = seam_and(coons_plate(4.2, 9e-9), 0.)
    model.add_member([model.add_line(model.add_point(0., 0., 9.), model.add_point(1., 0., 9.))])
    assert applied(model).reused


def test_a_plate_beside_the_strips_whose_plane_runs_past_them():
    """The surface of a plate has no end; only the plate counts."""
    def add(model):
        points = model.add_points(((7., 0., 0.), (8., 0., 0.), (8., 1., 1.), (7., 1., 1.)))
        return model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                              surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 1.)))
    model = seam_and(add)
    model.add_member([model.add_line(model.add_point(0., 0., 9.), model.add_point(1., 0., 9.))])
    assert applied(model).reused


def add_planes(model):
    """Two crossing plates and a beam on one of them, away from the panel."""
    first = model.add_plate(model.add_points(((9., -1., 0.), (11., -1., 0.), (11., 1., 0.), (9., 1., 0.))))
    second = model.add_plate(model.add_points(((9., 0., -1.), (11., 0., -1.), (11., 0., 1.), (9., 0., 1.))))
    return first, second


@pytest.mark.parametrize('on_shared_edge', (False, True))
def test_a_model_where_only_some_faces_are_neighbours(on_shared_edge):
    panel = strips(bow, .3, .6)
    model = panel.model
    plates = add_planes(model)
    model.add_member([model.faces[plates[0]].loop[0].edge])
    far = strips(level, .5, model=model, x0=20.)
    if on_shared_edge:
        panel.member((.3, 0.), (.3, 1.))
        far.member((.5, 0.), (.5, 1.))
    before = to_dict(model)
    result = applied(model)
    assert not result.reused
    kept = [row for row in to_dict(model)['faces'] if row['id'] in (*panel.faces, *far.faces)]
    assert kept == [row for row in before['faces'] if row['id'] in (*panel.faces, *far.faces)]
    shared = {panel.edges[(.3, 0.), (.3, 1.)], panel.edges[(.6, 0.), (.6, 1.)], far.edges[(.5, 0.), (.5, 1.)]}
    assert shared < {handle.id for handle in result.joint_edges}
    alone = GeometryModel()
    add_planes(alone)
    alone.add_member([alone.faces[min(alone.faces)].loop[0].edge])
    applied(alone)
    assert len(model.faces) == len(alone.faces) + 5
    assert len(attachments(model)) == len(attachments(alone)) + 2 * on_shared_edge


def test_a_sheet_operand():
    panel = strips(bow, .5)
    model = panel.model
    member = panel.member((.5, 0.), (.5, 1.))
    handles = [model.handle('sheet', next(iter(model.sheets))), model.handle('member', member)]
    result = apply_intersections(model, plan_intersections(model, handles, policy=POLICY), policy=POLICY)
    assert [row[1] for row in attachments(model)] == [member] and len(result.joint_edges) == 1


@pytest.mark.parametrize('options', (dict(planning_mode='topology_certified'), dict(seam_policy='ring_split')))
def test_other_planning_routes_give_the_same_attachments(options):
    policy = IntersectionBatchPolicy(**options)
    panel, reference = strips(bow, .5), strips(bow, .5)
    for item in (panel, reference):
        item.member((.5, 0.), (.5, 1.))
    applied(reference.model)
    result = applied(panel.model, policy)
    assert attachments(panel.model) == attachments(reference.model) and len(result.joint_edges) == 1


def test_a_store_of_finished_steps_gives_the_same_plan():
    from anygeometry import IntersectionReuse
    panel = strips(bow, .3, .6)
    model = panel.model
    panel.member((.3, 0.), (.3, 1.))
    add_planes(model)
    plan = plan_intersections(model, operands(model), policy=POLICY)
    store = IntersectionReuse()
    for _ in range(2):
        assert plan_intersections(model, operands(model), policy=POLICY, reuse=store).content_checksum == plan.content_checksum


@pytest.mark.parametrize('member', (False, True))
def test_every_proved_pair_counts_as_a_candidate_pair(member):
    """Three strips are three pairs, also the first and the last, whose boxes are apart."""
    for limit in (2, 3):
        model = strips(level, .3, .6).model
        if member:
            model.add_member([model.add_line(model.add_point(0., 0., 9.), model.add_point(1., 0., 9.))])
        policy = IntersectionBatchPolicy(max_candidate_pairs=limit)
        if limit == 2:
            with pytest.raises(GeometryError, match='candidate.pair'):
                plan_intersections(model, operands(model), policy=policy)
        else:
            assert applied(model, policy).reused


def test_a_callback_that_removes_a_face_ends_the_plan_at_every_step():
    """Of the faces; the member stage reads the model as before."""
    def build():
        panel = strips(bow, .5)
        model = panel.model
        model.add_sheet((model.add_plate(model.add_points(((9., 0., 0.), (10., 0., 0.), (10., 1., 0.), (9., 1., 0.)))),))
        model.add_member([model.add_line(model.add_point(0., 0., 9.), model.add_point(1., 0., 9.))])
        return model, panel.faces[1]

    def run(stop):
        model, face = build()
        calls = [0]
        def poll():
            calls[0] += 1
            if calls[0] == stop:
                model.remove_sheet(min(model.sheets))
                model.remove_face(face)
            return False
        handles, policy = operands(model), IntersectionBatchPolicy(cancellation_check=poll, member_face_connections=False)
        plan_intersections(model, handles, policy=policy)
        return calls[0]
    total = run(None)
    assert total > 20
    for stop in range(1, total + 1):
        with pytest.raises(GeometryError):
            run(stop)


def test_budget_cancellation_and_a_changed_model():
    panel = strips(bow, .5)
    model = panel.model
    panel.member((.5, 0.), (.5, 1.))
    assert_refused(model, 'budget exhausted', IntersectionBatchPolicy(max_predicates=20))
    polls = []
    def cancel(stop):
        polls.append(None)
        return len(polls) == stop
    applied_calls = IntersectionBatchPolicy(cancellation_check=lambda: cancel(0))
    plan_intersections(model, operands(model), policy=applied_calls)
    total = len(polls)
    assert total > 50
    for stop in (total // 3, total // 2):
        polls.clear()
        assert_refused(model, 'cancelled', IntersectionBatchPolicy(cancellation_check=lambda: cancel(stop)))
    polls.clear()
    def edit():
        polls.append(None)
        if len(polls) == total // 3:
            model.add_point(50., 50., 50.)
        return False
    with pytest.raises(GeometryError, match='changed'):
        plan_intersections(model, operands(model), policy=IntersectionBatchPolicy(cancellation_check=edit))
    plan = plan_intersections(model, operands(model), policy=POLICY)
    model.add_point(60., 60., 60.)
    with pytest.raises(GeometryError, match='stale'):
        apply_intersections(model, plan, policy=POLICY)


@pytest.mark.parametrize('rise', (0., .1))
@pytest.mark.parametrize('cuts', ((.5,), (.3, .6)))
def test_the_source_lineage_follows(rise, cuts):
    line = (0., 0., 1., 1.)
    panel = strips(NurbsSurface(1, 1, line, line, (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., rise)))), *cuts)
    source = panel.model
    panel.member((cuts[0], 0.), (cuts[0], 1.))
    prepared = clone_prepared_geometry(source)
    assert not applied(prepared).reused
    for face in panel.faces:
        receipt = cell_receipt(prepared, face)
        transfer = query_prepared_material_source_transfer(source, prepared, (receipt,))
        assert [cell.face.id for cell in transfer.source_cells] == [face]
        assert all(row[2:] == (0, 1) for row in transfer.edge_parameter_maps)
    del source, panel
    gc.collect()
