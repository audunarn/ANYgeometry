"""A face of a NURBS sheet that refuses a member stays visible: the answer is not certified complete (decision 233).

On main a straight member through a NURBS face and a plate was answered CROSS with a complete certificate
listing the plate crossing alone, and imprint/connect then attached the member without the NURBS crossing.
"""
from fractions import Fraction

import pytest

from anygeometry import GeometryError, GeometryModel
from anygeometry.automation import AutomationError, Command, CommandBatch, execute_query, plan_commands
from anygeometry.batch_intersections import apply_intersections, plan_intersections
from anygeometry.curved_intersections import edge_clear_of_face
from anygeometry.intersections import apply_imprint, plan_imprint, query_intersection
from anygeometry import BezierDirectrix, ExtrudedSurface
from anygeometry.exact_curves import EllipticArc
from anygeometry.line_ranges import LineRange
from anygeometry.plane_split import apply_plane_split, plan_plane_split
from anygeometry.policies import MutationPolicy
from anygeometry.support_curves import PlaneNurbsCurve
from anygeometry.nurbs import NurbsCurve, NurbsSurface
from anygeometry.tolerance import TolerancePolicy
from anygeometry.predicates import IntersectionKind
from anygeometry.structural import SheetTopologyPolicy
from anygeometry.surfaces import Plane

from test_nurbs_face_without_inverse import _bow_face, _quad
from test_nurbs_sweep_chart import cropped_rational_sweep

INCOMPLETE = "member_material_incomplete"
NOT_PLANAR = "face_line_clipping_requires_a_planar_support"
CURVED_TRIM = "curved_planar_trim_requires_a_qualified_curve_backend"
K = (0.0, 0.0, 1.0, 1.0)


def _square_surface():
    return NurbsSurface(1, 1, K, K, (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))))


def _nurbs(model):
    return _bow_face(model, _square_surface())


def _plate(model, z=1.0, x=0.0):
    return _quad(model, ((x, 0.0, z), (x + 1.0, 0.0, z), (x + 1.0, 1.0, z), (x, 1.0, z)),
                 Plane((x, 0.0, z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))


def _rounded_plate(model, z=1.0):
    """A planar face with one arc edge: line clipping refuses it."""
    a, b, c, d = (model.add_point(x, y, z) for x, y in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    edges = [model.add_line(a, b), model.add_arc(b, model.add_point(1.2, 0.5, z), c),
             model.add_line(c, d), model.add_line(d, a)]
    return model.add_face(edges, surface=Plane((0.0, 0.0, z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))


def _model(builders, ends):
    model = GeometryModel()
    faces = [build(model) for build in builders]
    sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    start, end = (model.add_point(*point) for point in ends)
    member = model.add_member([model.add_line(start, end)])
    return model, ("member", member), ("sheet", sheet)


CONTACTS = {
    "pierce": ((0.4, 0.4, -0.5), (0.4, 0.4, 1.5)),
    "ends_on_nurbs": ((0.4, 0.4, 0.0), (0.4, 0.4, 1.5)),
    "leans_through": ((0.2, 0.2, -0.1), (0.8, 0.8, 1.6)),
}


@pytest.mark.parametrize("contact", sorted(CONTACTS))
@pytest.mark.parametrize("nurbs_first", (False, True))
@pytest.mark.parametrize("sheet_first", (False, True))
def test_dropped_nurbs_face_leaves_the_answer_incomplete(contact, nurbs_first, sheet_first):
    builders = (_nurbs, _plate) if nurbs_first else (_plate, _nurbs)
    model, member, sheet = _model(builders, CONTACTS[contact])
    revision = model.revision
    result = query_intersection(model, *((sheet, member) if sheet_first else (member, sheet)))
    assert result.certificate is not None and not result.certificate.complete
    assert not result.classified
    assert INCOMPLETE in result.diagnostics and NOT_PLANAR in result.diagnostics
    # What was found is kept: the plate crossing at z = 1 and nothing from the refused face.
    assert [round(component.witnesses[0][2], 9) for component in result.components] == [1.0]
    assert model.revision == revision


@pytest.mark.parametrize("policy", ("imprint", "connect", "contact_only"))
def test_incomplete_answer_cannot_be_applied(policy):
    model, member, sheet = _model((_nurbs, _plate), CONTACTS["pierce"])
    revision = model.revision
    plan = plan_imprint(model, model.handle(*member), model.handle(*sheet), policy=policy)
    with pytest.raises(GeometryError, match="unqualified intersection plan"):
        apply_imprint(model, plan, policy=policy)
    assert model.revision == revision
    assert not model.attachments and not model.junctions


@pytest.mark.parametrize("case", ("pierce", "subclass_the_staged_copy_forgets"))
def test_automation_blocks_the_plan_and_names_the_refusal_in_the_query(case):
    builders, ends = (((_nurbs, _plate), CONTACTS["pierce"]) if case == "pierce"
                      else BATCH_AS_THE_QUERY["subclass_never_cleared"])
    model, member, sheet = _model(builders, ends)
    ref = lambda item: {"model_id": str(model.model_id), "kind": item[0], "id": item[1]}
    operands = {"first": ref(member), "second": ref(sheet)}
    command = Command("join", "imprint", {**operands, "policy": "imprint"})
    with pytest.raises(AutomationError, match=f"UNCLASSIFIED.*{INCOMPLETE}"):
        plan_commands(model, CommandBatch(1, "join", model.model_id, model.revision, (command,)))
    answer = execute_query(model, {"protocol_version": 1, "request_id": "q", "model_id": str(model.model_id),
                                   "expected_revision": model.revision, "operation": "intersection",
                                   "arguments": operands})
    assert INCOMPLETE in answer["diagnostics"]
    assert not model.attachments


def test_member_along_a_plate_shared_region_is_incomplete_when_it_reaches_the_nurbs_face():
    """The plate holds the whole member, which also lies on the NURBS face below it (same plane)."""
    model, member, sheet = _model((_nurbs, lambda m: _plate(m, z=0.0)), ((0.2, 0.5, 0.0), (0.8, 0.5, 0.0)))
    result = query_intersection(model, member, sheet)
    assert result.kind is IntersectionKind.CONTAINED
    assert not result.classified and INCOMPLETE in result.diagnostics


def test_nurbs_face_out_of_reach_keeps_the_complete_answer():
    model, member, sheet = _model((_nurbs, lambda m: _plate(m, x=5.0)), ((5.4, 0.4, 0.5), (5.4, 0.4, 1.5)))
    result = query_intersection(model, member, sheet)
    assert result.kind is IntersectionKind.CROSS and result.classified
    assert INCOMPLETE not in result.diagnostics


def test_another_refused_face_on_a_nurbs_sheet_is_kept_visible_too():
    """The member is nowhere near the NURBS face; the curved plate it goes through is the one dropped."""
    def far_nurbs(model):
        surface = NurbsSurface(1, 1, K, K, (((9.0, 0.0, 0.0), (9.0, 1.0, 0.0)), ((10.0, 0.0, 0.0), (10.0, 1.0, 0.0))))
        return _bow_face(model, surface)

    model, member, sheet = _model((far_nurbs, _rounded_plate, lambda m: _plate(m, z=2.0)),
                                  ((0.4, 0.4, 0.5), (0.4, 0.4, 2.5)))
    result = query_intersection(model, member, sheet)
    assert not result.classified
    assert INCOMPLETE in result.diagnostics and CURVED_TRIM in result.diagnostics
    assert [round(component.witnesses[0][2], 9) for component in result.components] == [2.0]


BULGE_KNOTS = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
# Flat boundary at z = 0, the middle of the patch at z = 1.
BULGE_NET = tuple(tuple((i / 2, j / 2, 4.0 if i == j == 1 else 0.0) for j in range(3)) for i in range(3))


class _Derived(NurbsSurface):
    pass


@pytest.mark.parametrize("surface", (NurbsSurface, _Derived))
def test_a_bulge_above_the_boundary_is_in_reach(surface):
    def bulge(model):
        return _bow_face(model, surface(2, 2, BULGE_KNOTS, BULGE_KNOTS, BULGE_NET))

    model, member, sheet = _model((bulge, lambda m: _plate(m, z=2.0)), ((0.5, 0.5, 0.5), (0.5, 0.5, 2.5)))
    result = query_intersection(model, member, sheet)
    assert not result.classified and INCOMPLETE in result.diagnostics


@pytest.mark.parametrize("policy", ("imprint", "connect"))
def test_batch_planning_reaches_a_bulge_above_the_boundary(policy):
    """Batch planning bounded a NURBS face by its boundary curves and skipped the member without a word."""
    def bulge(model):
        return _bow_face(model, NurbsSurface(2, 2, BULGE_KNOTS, BULGE_KNOTS, BULGE_NET))

    model, member, sheet = _model((bulge, lambda m: _plate(m, z=2.0)), ((0.5, 0.5, 0.5), (0.5, 0.5, 2.5)))
    revision = model.revision
    with pytest.raises(GeometryError, match="NURBS support are not certified"):
        plan = plan_intersections(model, [model.handle(*member), model.handle(*sheet)], policy=policy)
        apply_intersections(model, plan, policy=policy)
    assert model.revision == revision and not model.attachments


def test_batch_planning_still_connects_a_member_out_of_a_nurbs_faces_reach():
    model, member, sheet = _model((_nurbs, lambda m: _plate(m, x=5.0)), ((5.4, 0.4, 0.5), (5.4, 0.4, 1.5)))
    plan = plan_intersections(model, [model.handle(*member), model.handle(*sheet)], policy="connect")
    apply_intersections(model, plan, policy="connect")
    assert model.attachments


def test_a_far_unrelated_face_does_not_widen_another_faces_reach():
    def wide_plate(model):
        return _quad(model, ((0.0, 0.0, 1.0), (1e5, 0.0, 1.0), (1e5, 1.0, 1.0), (0.0, 1.0, 1.0)),
                     Plane((0.0, 0.0, 1.0), (1e5, 0.0, 0.0), (0.0, 1.0, 0.0)))

    model, member, sheet = _model((_nurbs, wide_plate), ((0.4, 0.4, 5e-8), (0.4, 0.4, 1.5)))
    result = query_intersection(model, member, sheet)
    assert result.classified and INCOMPLETE not in result.diagnostics


@pytest.mark.parametrize("split", (False, True))
def test_a_member_clearing_the_nurbs_face_by_millimetres_is_answered_however_it_is_divided(split):
    model = GeometryModel()
    faces = [_nurbs(model), _plate(model, z=1.0)]
    sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    heights = (0.005, 0.5, 10.0) if split else (0.005, 10.0)
    vertices = [model.add_point(0.4, 0.4, z) for z in heights]
    member = model.add_member([model.add_line(a, b) for a, b in zip(vertices, vertices[1:])])
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert result.kind is IntersectionKind.CROSS and result.classified
    plan = plan_intersections(model, [model.handle("member", member), model.handle("sheet", sheet)], policy="connect")
    apply_intersections(model, plan, policy="connect")
    assert model.attachments


@pytest.mark.parametrize("other", ("curved_plate", "warped_quad"))
def test_an_ordinary_refused_face_out_of_reach_is_still_ruled_out(other):
    def build(model):
        if other == "curved_plate":
            return _rounded_plate(model, z=5.0)
        return _quad(model, ((0.0, 0.0, 4.9), (1.0, 0.0, 5.1), (1.0, 1.0, 4.9), (0.0, 1.0, 5.1)))

    model, member, sheet = _model((_nurbs, build, lambda m: _plate(m, z=1.0)), ((0.4, 0.4, 0.5), (0.4, 0.4, 1.5)))
    result = query_intersection(model, member, sheet)
    assert result.classified and INCOMPLETE not in result.diagnostics


def test_a_very_shallow_arc_trim_is_not_cleared_by_its_rounded_box():
    """The computed box of a circle of radius about 1.4e8 ends 3e-8 inside the curve it evaluates to."""
    model = GeometryModel()
    a, b, c, d = (model.add_point(x, y, 0.1991) for x, y in
                  ((500.0, 0.5), (-500.0, 0.5), (-500.0, -0.5), (500.0, -0.5)))
    arc = model.add_arc(a, model.add_point(0.0, 0.5, 0.2), b)
    face = model.add_face([arc, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    on_arc = model.evaluate_edge_many(arc, [0.4999])[0]
    below, above = (model.add_point(float(on_arc[0]), float(on_arc[1]), float(on_arc[2]) + dz)
                    for dz in (-1e-9, 0.5))
    probe = model.add_line(below, above)
    assert not edge_clear_of_face(model, probe, face)


def test_a_curved_member_is_not_told_it_misses_a_subclassed_bulge():
    """The bound of a NurbsSurface subclass was its boundary alone, so the arc was answered DISJOINT."""
    def bulge(model):
        return _bow_face(model, _Derived(2, 2, BULGE_KNOTS, BULGE_KNOTS, BULGE_NET))

    model = GeometryModel()
    faces = [bulge(model), _plate(model, z=1.25)]
    sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    start, mid, end = (model.add_point(*p) for p in ((0.5, 0.25, 0.5), (0.5, 0.5, 1.0), (0.5, 0.25, 1.5)))
    member = model.add_member([model.add_arc(start, mid, end)])
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert not result.classified
    with pytest.raises(GeometryError):
        plan = plan_imprint(model, model.handle("member", member), model.handle("sheet", sheet), policy="connect")
        apply_imprint(model, plan, policy="connect")
    assert not model.attachments


def test_batch_planning_keeps_its_answer_for_a_coons_face_on_a_nurbs_chart():
    """A cropped sweep is a Coons face whose domain borrows the whole NURBS chart: not a NURBS face."""
    model, face, _profile, _connectors = cropped_rational_sweep()
    sheet = model.add_sheet([face, _plate(model, z=1.5, x=2.0)],
                            policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    start, end = model.add_point(2.5, 0.1, 0.0), model.add_point(2.5, 0.1, 2.0)
    member = model.add_member([model.add_line(start, end)])
    plan = plan_intersections(model, [model.handle("member", member), model.handle("sheet", sheet)], policy="connect")
    apply_intersections(model, plan, policy="connect")
    assert model.attachments


def test_batch_planning_reaches_a_nurbs_face_as_far_as_the_query_does():
    model, member, sheet = _model((_nurbs, _plate), ((0.4, 0.4, 5e-9), (0.4, 0.4, 1.5)))
    assert not query_intersection(model, member, sheet).classified
    with pytest.raises(GeometryError, match="NURBS support are not certified"):
        plan_intersections(model, [model.handle(*member), model.handle(*sheet)], policy="connect")


def _wide(model):
    """A flat NURBS strip 12000 long: the reach of a pair grows with their joint size."""
    return _bow_face(model, NurbsSurface(1, 1, K, K, (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                                                     ((12000.0, 0.0, 0.0), (12000.0, 1.0, 0.0)))))


def _derived_square(model):
    return _bow_face(model, _Derived(1, 1, K, K, _square_surface().controls))


BATCH_AS_THE_QUERY = {
    "joint_size": ((_wide, lambda m: _plate(m, z=9600.0)), ((0.4, 0.4, 1.5e-8), (0.4, 0.4, 12000.0))),
    "rounding_allowance": ((_nurbs, _plate), ((0.4, 0.4, 1.000001e-8), (0.4, 0.4, 1.5))),
    "subclass_never_cleared": ((_derived_square, lambda m: _plate(m, x=5.0)), ((5.4, 0.4, 0.5), (5.4, 0.4, 1.5))),
}


@pytest.mark.parametrize("case", sorted(BATCH_AS_THE_QUERY))
@pytest.mark.parametrize("policy", ("imprint", "connect"))
def test_batch_planning_refuses_what_the_query_cannot_answer(case, policy):
    builders, ends = BATCH_AS_THE_QUERY[case]
    model, member, sheet = _model(builders, ends)
    assert not query_intersection(model, member, sheet).classified
    with pytest.raises(GeometryError, match="NURBS support are not certified"):
        plan_intersections(model, [model.handle(*member), model.handle(*sheet)], policy=policy)


def _coons_bulging_past_its_vertices(model, z=1.0, lift=5e-7):
    """A topology-backed Coons face whose boundary curves miss the vertices within the curve-fit tolerance."""
    corners = ((0.0, 0.0, z), (1.0, 0.0, z), (1.0, 1.0, z), (0.0, 1.0, z))
    vertices = [model.add_point(*p) for p in corners]
    edges = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        ends = tuple((x, y, z - lift) for x, y, _z in (a, b))
        middle = tuple((p + q) / 2 for p, q in zip(a, b))
        edges.append(model.add_curve(vertices[i], vertices[(i + 1) % 4],
                                     NurbsCurve(1, (0.0, 0.0, 0.5, 1.0, 1.0), (ends[0], middle, ends[1]))))
    return model.add_face(edges)


def test_coons_corners_off_the_vertices_do_not_clear_the_face():
    model = GeometryModel(tolerance=TolerancePolicy(curve_fit_residual=1e-6))
    faces = [_coons_bulging_past_its_vertices(model), _nurbs(model), _plate(model, z=2.0)]
    sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    member = model.add_member([model.add_line(model.add_point(0.5, 0.5, 1.00000025), model.add_point(0.5, 0.5, 2.5))])
    result = query_intersection(model, ("member", member), ("sheet", sheet))
    assert not result.classified and INCOMPLETE in result.diagnostics


def test_an_elliptic_arc_far_round_its_angle_is_never_cleared():
    """Its computed extrema lose the angle: the box ended 7e-7 inside the arc."""
    model = GeometryModel()
    curve = EllipticArc((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 10000000000250.0, 3.0)
    start, end = (model.add_point(*map(float, curve.evaluate(t))) for t in (0.0, 1.0))
    arc = model.add_curve(start, end, curve)
    face = model.add_face([model.add_line(a, b) for a, b in _loop(model, (
        (0.9999995, -0.5, 0.0), (0.9999995, 0.5, 0.0), (0.9999995, 0.5, 2.0), (0.9999995, -0.5, 2.0)))])
    assert not edge_clear_of_face(model, arc, face)


def _loop(model, points):
    vertices = [model.add_point(*p) for p in points]
    return [(vertices[i], vertices[(i + 1) % len(vertices)]) for i in range(len(vertices))]


def test_a_coons_side_of_several_edges_is_not_cleared_by_rounding():
    """The corner of a chained side is evaluated at a local parameter a little off 1, past the vertex box."""
    model = GeometryModel()
    vertices = [model.add_point(*p) for p in ((0.0, 0.0, 1.0), (1000.0, 0.0, 1.0), (1000.1, 0.0, 1.0),
                                              (1000.1, 1.0, 1.0), (0.0, 1.0, 1.0))]
    short = NurbsCurve(1, (0.0, 0.0, 0.9999999, 1.0, 1.0),
                       ((1000.0, 0.0, 1.0), (1000.05, 0.0, 0.99), (1000.1, 0.0, 1.0)))
    edges = [model.add_line(vertices[0], vertices[1]), model.add_curve(vertices[1], vertices[2], short),
             model.add_line(vertices[2], vertices[3]), model.add_line(vertices[3], vertices[4]),
             model.add_line(vertices[4], vertices[0])]
    face = model.add_face(edges, corners=(0, 2, 3, 4))
    point = tuple(map(float, model.face_support_point(face, 0.95, 0.1)))
    probe = model.add_line(model.add_point(point[0], point[1], 1.000000025), model.add_point(point[0], point[1], 2.5))
    assert not edge_clear_of_face(model, probe, face)


def test_an_ill_conditioned_arc_trim_is_not_cleared_by_its_box():
    """The circle through these three points is built 5e-4 off; its box stops short of the authored one."""
    model = GeometryModel()
    a, mid, c, d, e = (model.add_point(*p) for p in ((500.0, 0.0, 1.0), (-500.0, 0.00105, 1.0), (-500.0, 0.0, 1.0),
                                                     (-500.0, -1.0, 1.0), (500.0, -1.0, 1.0)))
    face = model.add_face([model.add_arc(a, mid, c), model.add_line(c, d), model.add_line(d, e), model.add_line(e, a)],
                          surface=Plane((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    probe = model.add_line(model.add_point(0.0, 500.00052498, 0.5), model.add_point(0.0, 500.00052498, 2.5))
    assert not edge_clear_of_face(model, probe, face)


def test_a_long_coons_chain_evaluated_far_past_its_box_is_not_cleared():
    """A knot span of 3e-14 turns the rounding of the local parameter into 0.016 of height."""
    model = GeometryModel()
    points = [(i / 16, 0.00082 * (i % 2), 1.0) for i in range(33)] + [(2.1, 0.0, 1.0), (2.1, 1.0, 1.0), (0.0, 1.0, 1.0)]
    vertices = [model.add_point(*p) for p in points]
    short = NurbsCurve(1, (0.0, 0.0, 1.0 - 3e-14, 1.0, 1.0), ((2.0, 0.0, 1.0), (2.05, 0.0, 0.96), (2.1, 0.0, 1.0)))
    edges = [model.add_curve(a, b, short) if i == 32 else model.add_line(a, b)
             for i, (a, b) in enumerate(zip(vertices, vertices[1:] + vertices[:1]))]
    face = model.add_face(edges, corners=(0, 33, 34, 35))
    x, y = map(float, model.face_support_point(face, 0.85, 0.1)[:2])
    probe = model.add_line(model.add_point(x, y, 1.01), model.add_point(x, y, 2.5))
    assert not edge_clear_of_face(model, probe, face)


def test_a_four_edge_curved_coons_face_out_of_reach_is_still_ruled_out():
    model, member, sheet = _model(
        (_nurbs, lambda m: _coons_bulging_past_its_vertices(m, z=5.0, lift=0.0), lambda m: _plate(m, z=1.0)),
        ((0.4, 0.4, 0.5), (0.4, 0.4, 1.5)))
    result = query_intersection(model, member, sheet)
    assert result.classified and INCOMPLETE not in result.diagnostics


def _split_square(model):
    """Half of a NURBS square cut by a plane: its new edge is a ``PlaneNurbsCurve``."""
    face = _nurbs(model)
    plan = plan_plane_split(model, [face], Plane((0.5, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    apply_plane_split(model, plan, policy=MutationPolicy.IMPRINT)
    return next(item for item in model.faces
                if any(type(model.edges[use.edge].curve) is PlaneNurbsCurve for use in model.faces[item].loop))


def _extrusion(model):
    controls = ((0.0, 0.0, 5.0), (1.0, 2.0, 5.0), (2.0, -1.0, 5.0), (3.0, 1.0, 5.0))
    vector = (0.25, 0.0, 1.5)
    points = model.add_points(controls)
    face = model.extrude((model.add_spline(points[0], points[1:-1], points[-1]),), vector)[0]
    model.set_face_surface(face, ExtrudedSurface(BezierDirectrix(controls), vector))
    return face


def _coons_with_one_curved_side_and_one_divided_straight_side(model):
    a, b, c, d, e = model.add_points(((0.0, 0.0, 5.0), (0.5, 0.0, 5.0), (1.0, 0.0, 5.0),
                                      (1.0, 1.0, 5.0), (0.0, 1.0, 5.0)))
    via = model.add_point(1.0, 0.5, 5.1)
    edges = [model.add_line(a, b), model.add_line(b, c), model.add_arc(c, via, d), model.add_line(d, e),
             model.add_line(e, a)]
    return model.add_face(edges, corners=(0, 2, 3, 4))


@pytest.mark.parametrize("build", (_extrusion, _coons_with_one_curved_side_and_one_divided_straight_side))
def test_a_distant_refused_face_of_an_ordinary_kind_is_ruled_out(build):
    model, member, sheet = _model((_nurbs, build, lambda m: _plate(m, z=1.0)), ((0.4, 0.4, 0.5), (0.4, 0.4, 1.5)))
    result = query_intersection(model, member, sheet)
    assert result.classified and INCOMPLETE not in result.diagnostics


def test_a_distant_half_of_a_split_nurbs_face_is_ruled_out():
    model, member, sheet = _model((_split_square, lambda m: _plate(m, z=1.0)), ((0.4, 0.4, 0.5), (0.4, 0.4, 1.5)))
    result = query_intersection(model, member, sheet)
    assert result.classified and INCOMPLETE not in result.diagnostics
    plan = plan_intersections(model, [model.handle(*member), model.handle(*sheet)], policy="connect")
    apply_intersections(model, plan, policy="connect")
    assert model.attachments


@pytest.mark.parametrize("split", (False, True))
def test_a_divided_retained_line_side_is_straight_to_the_coons_guard(split):
    def coons(model):
        a, b = (0.0, 0.0, 5.0), (1.0, 0.0, 5.0)
        stops = (0, Fraction(1, 2), 1) if split else (0, 1)
        points = [a] + ([(0.5, 0.0, 5.0)] if split else []) + [b, (1.0, 1.0, 5.0), (0.0, 1.0, 5.0)]
        vertices = [model.add_point(*p) for p in points]
        edges = [model.add_curve(vertices[i], vertices[i + 1], LineRange(a, b, stops[i:i + 2]))
                 for i in range(len(stops) - 1)]
        edges += [model.add_line(x, y) for x, y in zip(vertices[len(edges):], vertices[len(edges) + 1:] + vertices[:1])]
        return model.add_face(edges, corners=(0, 2, 3, 4) if split else (0, 1, 2, 3))

    model, member, sheet = _model((_nurbs, coons, lambda m: _plate(m, z=1.0)), ((0.4, 0.4, 0.5), (0.4, 0.4, 1.5)))
    result = query_intersection(model, member, sheet)
    assert result.classified and INCOMPLETE not in result.diagnostics


def test_a_faces_bounds_are_computed_once_however_many_members_are_paired_with_it(monkeypatch):
    def planned(members):
        model = GeometryModel()
        faces = [_quad(model, ((0.0, 0.0, 1.0), (10.0, 0.0, 1.0), (10.0, 10.0, 1.0), (0.0, 10.0, 1.0)),
                       Plane((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))]
        for x in (20.0, 22.0, 24.0):
            faces.append(_bow_face(model, NurbsSurface(
                1, 1, K, K, (((x, 0.0, 0.0), (x, 1.0, 0.0)), ((x + 1.0, 0.0, 0.0), (x + 1.0, 1.0, 0.0))))))
        sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
        parents = [("sheet", sheet)]
        for index in range(members):
            y = 1.0 + index
            start, end = model.add_point(0.4, y, -0.5), model.add_point(0.4, y, 1.5)
            parents.append(("member", model.add_member([model.add_line(start, end)])))
        asked, bounds = [], GeometryModel.conservative_face_bounds

        def counting(self, face_id):
            asked.append(face_id)
            return bounds(self, face_id)

        with monkeypatch.context() as patch:
            patch.setattr(GeometryModel, "conservative_face_bounds", counting)
            plan = plan_intersections(model, parents, policy="connect")
        assert len(plan.contacts) == members
        return sorted(asked)

    assert planned(3) == planned(1)
