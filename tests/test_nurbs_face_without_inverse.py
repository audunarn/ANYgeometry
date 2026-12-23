"""A NurbsSurface support has no local (u, v) inverse: every route that needs one refuses with a typed answer.

The owner's case is the deck (z = 2.5, four straight lines, so a topology-backed planar face) against the
real bow patches; on main it ended in AttributeError from ``NurbsSurface.local_uv``.
"""
import pytest

from anygeometry import GeometryError, GeometryModel
from anygeometry.bow_example import bow_two_patch
from anygeometry.intersections import query_intersection
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.predicates import IntersectionKind
from anygeometry.structural import SheetTopologyPolicy
from anygeometry.surfaces import Cone, Cylinder, Plane, RuledSurface

FACE_REFUSAL = "nurbs_support_face_pair_not_certified"
NO_INVERSE = "has no local (u, v) inverse"

DECK = ((15.5, -7.0, 2.5), (21.0, -7.0, 2.5), (21.0, 7.0, 2.5), (15.5, 7.0, 2.5))


def _bow_face(model, surface):
    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    vertices = [model.add_point(*map(float, surface.exact_point(*uv))) for uv in corners]
    edges = [
        model.add_curve(vertices[i], vertices[(i + 1) % 4],
                        CurveOnSurface(surface, NurbsCurve(1, (0.0, 0.0, 1.0, 1.0),
                                                           (corners[i], corners[(i + 1) % 4]))))
        for i in range(4)
    ]
    return model.add_face(edges, surface=surface)


def _quad(model, points, surface=None):
    vertices = [model.add_point(*p) for p in points]
    edges = [model.add_line(vertices[i], vertices[(i + 1) % 4]) for i in range(4)]
    return model.add_face(edges) if surface is None else model.add_face(edges, surface=surface)


def _deck(model):
    return _quad(model, DECK)


def _ruled(model):
    return _quad(model, DECK, RuledSurface((DECK[0], DECK[1]), (DECK[3], DECK[2])))


def _warped(model):
    return _quad(model, ((15.5, -7.0, 2.4), (21.0, -7.0, 2.6), (21.0, 7.0, 2.4), (15.5, 7.0, 2.6)))


def _cylinder(model):
    """A quarter pipe along y through the bow, axis (17, y, 1.5), radius 1."""
    surface = Cylinder((17.0, -7.0, 1.5), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), 1.0, 14.0, 0.0, 1.5707963267948966)
    point = lambda u, v: model.add_point(*map(float, surface.evaluate(u, v)))
    a, b, c, d = point(0.0, 0.0), point(1.0, 0.0), point(1.0, 1.0), point(0.0, 1.0)
    return model.add_face([model.add_arc(a, point(0.5, 0.0), b), model.add_line(b, c),
                           model.add_arc(c, point(0.5, 1.0), d), model.add_line(d, a)], surface=surface)


@pytest.mark.parametrize("partner", (_deck, _ruled, _warped, _cylinder))
@pytest.mark.parametrize("bow_created_first", (False, True))
@pytest.mark.parametrize("side", (0, 1))
def test_face_pair_refuses_typed_in_both_orders(partner, bow_created_first, side):
    model = GeometryModel()
    surface = bow_two_patch()[side]
    if bow_created_first:
        bow, other = _bow_face(model, surface), partner(model)
    else:
        other, bow = partner(model), _bow_face(model, surface)
    revision = model.revision
    for first, second in ((other, bow), (bow, other)):
        result = query_intersection(model, first, second)
        assert result.kind is IntersectionKind.UNCLASSIFIED
        assert result.diagnostics == (FACE_REFUSAL,)
        assert result.components == ()
    assert model.revision == revision


def test_far_apart_face_pair_stays_disjoint():
    model = GeometryModel()
    deck = _quad(model, tuple((x, y, 50.0) for x, y, _z in DECK))
    bow = _bow_face(model, bow_two_patch()[0])
    for first, second in ((deck, bow), (bow, deck)):
        assert query_intersection(model, first, second).kind is IntersectionKind.DISJOINT


@pytest.mark.parametrize("face_first", (False, True))
def test_line_through_a_nurbs_face_refuses_typed(face_first):
    model = GeometryModel()
    bow = _bow_face(model, bow_two_patch()[0])
    line = model.add_line(model.add_point(17.0, 1.0, 0.0), model.add_point(17.0, 6.0, 4.0))
    operands = (("face", bow), ("edge", line)) if face_first else (("edge", line), ("face", bow))
    result = query_intersection(model, *operands)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert result.components == ()
    assert any(NO_INVERSE in diagnostic for diagnostic in result.diagnostics)


@pytest.mark.parametrize("bow_first", (False, True))
def test_face_sharing_the_bow_keel_edge_refuses_typed(bow_first):
    model = GeometryModel()
    surface = bow_two_patch()[0]
    bow = _bow_face(model, surface)
    keel = next(use.edge for use in model.faces[bow].loop
                if all(model.vertex_position(v)[1] == 0.0
                       for v in (model.edges[use.edge].start, model.edges[use.edge].end))
                and max(model.vertex_position(model.edges[use.edge].start)[2],
                        model.vertex_position(model.edges[use.edge].end)[2]) < 1.0)
    a, b = model.edges[keel].start, model.edges[keel].end
    under_b = model.add_point(float(model.vertex_position(b)[0]), 0.0, -2.0)
    under_a = model.add_point(float(model.vertex_position(a)[0]), 0.0, -2.0)
    web = model.add_face([keel, model.add_line(b, under_b), model.add_line(under_b, under_a),
                          model.add_line(under_a, a)])
    result = query_intersection(model, *((bow, web) if bow_first else (web, bow)))
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert result.diagnostics == (FACE_REFUSAL,)
    assert result.components == ()


def _inverting(surface):
    """A NurbsSurface subclass that does supply an inverse: only the flat unit square is inverted."""

    class Inverting(NurbsSurface):
        def local_uv(self, point):
            return (float(point[0]), float(point[1]))

    return Inverting(surface.degree_u, surface.degree_v, surface.knots_u, surface.knots_v, surface.controls)


def test_a_nurbs_subclass_with_an_inverse_is_still_answered():
    model = GeometryModel()
    k = (0.0, 0.0, 1.0, 1.0)
    square = NurbsSurface(1, 1, k, k, (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))))
    face = _bow_face(model, _inverting(square))
    assert model.face_local_uv(face, (0.5, 0.25, 0.0)) == (0.5, 0.25)
    wall = _quad(model, ((0.5, 0.0, -1.0), (0.5, 1.0, -1.0), (0.5, 1.0, 1.0), (0.5, 0.0, 1.0)))
    for first, second in ((face, wall), (wall, face)):
        assert query_intersection(model, first, second).kind is IntersectionKind.CROSS


@pytest.mark.parametrize("nurbs_first, reason", ((True, "a Cone meets a Plane, Cylinder or Cone"),
                                                  (False, FACE_REFUSAL)))
def test_a_refusal_reached_before_the_inversion_is_unchanged(nurbs_first, reason):
    """NURBS first, the cone apex fails before any NURBS inversion (answered so before this fix, and the exact
    pair engine names the reason). Cone first, the inversion comes first and used to end in AttributeError."""
    model = GeometryModel()
    k = (0.0, 0.0, 1.0, 1.0)
    square = NurbsSurface(1, 1, k, k, (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))))
    face = _bow_face(model, square)
    surface = Cone((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 0.0, 1.0, 1.0, 0.0, 1.5707963267948966)
    point = lambda u, v: model.add_point(*map(float, surface.evaluate(u, v)))
    apex, b, c = point(0.0, 0.0), point(0.0, 1.0), point(1.0, 1.0)
    cone = model.add_face([model.add_line(apex, b), model.add_arc(b, point(0.5, 1.0), c),
                           model.add_line(c, apex)], surface=surface)
    result = query_intersection(model, *((face, cone) if nurbs_first else (cone, face)))
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert result.diagnostics == (reason,)


def _arc_member(model):
    """An arc that meets z = 0 once at (0.5, 0.75, 0), continued straight up through z = 1."""
    a, via, b, c = (model.add_point(*p) for p in
                    ((0.5, 0.25, -0.5), (0.5, 0.75, 0.0), (0.5, 0.25, 0.5), (0.5, 0.25, 1.5)))
    return model.add_member([model.add_arc(a, via, b), model.add_line(b, c)])


@pytest.mark.parametrize("target_first", (False, True))
@pytest.mark.parametrize("with_plate", (False, True))
def test_curved_member_never_answers_without_the_nurbs_face(with_plate, target_first):
    """A sheet of a NURBS face and a plate above it: the plate crossing alone is not the answer."""
    model = GeometryModel()
    k = (0.0, 0.0, 1.0, 1.0)
    square = NurbsSurface(1, 1, k, k, (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))))
    faces = [_bow_face(model, square)]
    if with_plate:
        faces.append(_quad(model, ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
                           Plane((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))))
    sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    member = _arc_member(model)
    target = ("sheet", sheet)
    result = query_intersection(model, *((target, ("member", member)) if target_first else (("member", member), target)))
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert result.components == ()
    assert any(NO_INVERSE in diagnostic for diagnostic in result.diagnostics)


@pytest.mark.parametrize("message", ("no batch evaluation", "reference patch has no local (u, v) inverse"))
def test_another_projection_failure_on_a_nurbs_face_keeps_its_answer(message):
    """Only the missing inverse refuses the whole member: another refused face keeps the rest, marked incomplete."""

    class FailsInBatches(NurbsSurface):
        def evaluate_many(self, uv):
            if len(uv) > 16:
                raise GeometryError(message)
            return super().evaluate_many(uv)

    model = GeometryModel()
    k = (0.0, 0.0, 1.0, 1.0)
    faces = [_bow_face(model, FailsInBatches(1, 1, k, k, (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                                                        ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))))),
             _quad(model, ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
                   Plane((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))]
    sheet = model.add_sheet(faces, policy=SheetTopologyPolicy(connectivity="allow_disconnected"))
    result = query_intersection(model, ("member", _arc_member(model)), ("sheet", sheet))
    assert result.kind is IntersectionKind.CROSS
    assert len(result.components) == 1
    assert not result.classified and "member_material_incomplete" in result.diagnostics


@pytest.mark.parametrize("method", ("face_local_uv", "face_support_local_uv", "face_local_uv_many",
                                    "project_to_face"))
def test_model_inversion_of_a_nurbs_face_raises_geometry_error(method):
    model = GeometryModel()
    surface = bow_two_patch()[0]
    bow = _bow_face(model, surface)
    point = tuple(map(float, surface.exact_point(0.5, 0.25)))
    argument = [point] if method == "face_local_uv_many" else point
    with pytest.raises(GeometryError, match=r"has no local \(u, v\) inverse"):
        getattr(model, method)(bow, argument)
