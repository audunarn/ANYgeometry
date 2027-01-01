"""An opening over a plate's edge in a model that has an edge or a surface of any type, on parts that the opening does not touch.

The check for changes that an edit would undo takes a checksum of every shape in the model. Until 2027-01-01 it knew five of the types of curves,
and the opening was refused with ``unsupported curve type``.
"""
import ast
import dataclasses
import functools
import inspect
import math
import textwrap

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, CoonsSurface, EntityRef, FeatureOutputRef, GeometryModel, OrientedEdge, SketchDefinition,
                         apply_imprint, apply_intersections, from_dict, plan_imprint, plan_intersections, serialization, sketch_wire_edge_keys,
                         to_dict)
from anygeometry import _cut_lineage
from anygeometry.branch_algebra import BezierRuledSupport
from anygeometry.branch_curves import BezierQuadricCurve
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import BezierDirectrix
from anygeometry.generators import cone, cylinder
from anygeometry.line_ranges import LineRange
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
from anygeometry.operations import transform
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.rational_conic_span import RationalConicSpan
from anygeometry.surfaces import Cylinder, ExtrudedSurface, RuledSurface

SHEET = NurbsSurface(2, 2, (0., 0., 0., 1., 1., 1.), (0., 0., 0., 1., 1., 1.),
                     tuple(tuple((i-1., j-1., (1., -1., 1.)[i]+(1., -1., 1.)[j]) for j in range(3)) for i in range(3)))


def curves_of(model, kind):
    return [edge.curve for _number, edge in sorted(model.edges.items()) if type(edge.curve).__name__ == kind]


def crossing(first, *others):
    """Two walls, joined where they cross."""
    for other in others:
        if isinstance(other, GeometryModel):
            first.insert_model(other)
        else:
            first.add_plate(first.add_points(other))
    plan = plan_intersections(first, [EntityRef("face", face) for face in sorted(first.faces)], policy=ConnectionIntent.CONNECT)
    apply_intersections(first, plan, policy=ConnectionIntent.CONNECT)
    return first


def two_pipes():
    return crossing(cylinder(1., 6., origin=(0, 0, -3.), circumferential_segments=3),
                    cylinder(.6, 3., axis=(1, 0, 0), radial_direction=(0, 1, 0), circumferential_segments=3))


def cone_and_pipe():
    return crossing(cone(1.5, .5, 3., origin=(0, 0, -1.5), circumferential_segments=4),
                    cylinder(.3, 3., origin=(0, .1, 0), axis=(math.cos(.26), 0., math.sin(.26)), radial_direction=(0, 1, 0),
                             circumferential_segments=4))


def bowl():
    model = GeometryModel()
    corners = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    at = [model.add_point(*SHEET.evaluate(*place)) for place in corners]
    model.add_face([model.add_curve(at[k], at[(k+1) % 4], CurveOnSurface(SHEET, NurbsCurve(1, (0., 0., 1., 1.), (corners[k], corners[(k+1) % 4]))))
                    for k in range(4)], surface=SHEET)
    return model


def bowl_and_deck():
    return crossing(bowl(), ((-2, -2, .5), (2, -2, .5), (2, 2, .5), (-2, 2, .5)))


def skew_pipes():
    """Two parts of cylinders whose curve turns back: made by the certified route."""
    from test_r4_nonparallel_cylinders import _skew
    model, first, second = _skew(-1.)
    with experimental_angular_patch(), experimental_trim_membership():
        apply_imprint(model, plan_imprint(model, first, second, policy="connect"), policy="connect")
    return model


def wall_and_deck():
    from test_r4_generated_event import model_pair
    model, deck, side = model_pair(start=0, sweep=1.7, plate_points=((2, -8, 1), (8, -8, 1), (8, 8, 1), (2, 8, 1)))
    with experimental_angular_patch(), experimental_trim_membership():
        apply_intersections(model, plan_intersections(model, (deck, side), policy="connect"), policy="connect")
    return model


def two_sheets():
    from nurbs_surface_intersection.test_saved_curve import computed
    return [NurbsSurfaceIntersectionCurve(curve) for curve in computed("two curves")[2]]


def bezier(height):
    lines = tuple((0., y, height) for y in (0., .3, .6, 1.))
    return BezierQuadricCurve(BezierRuledSupport(lines, (1., 0., 0.)), Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 2., 51.), 0., 1.)


# Of each type two different curves, so that one can be put in the place of the other.
CURVES = {
    "LineRange": lambda: [LineRange((.123456789, -.78, z), (1.23, .98, z)) for z in (.5, .6)],
    "RationalConicSpan": lambda: [RationalConicSpan((0, 0, z), (3, 0, 0), (0, 3, 0), (0, 1)) for z in (1, 2)],
    "RetainedCylinderBranch": lambda: curves_of(skew_pipes(), "RetainedCylinderBranch"),
    "AlgebraicTrimSpan": lambda: curves_of(wall_and_deck(), "AlgebraicTrimSpan"),
    "EllipticArc": lambda: [EllipticArc((0., 0., z), (2., 0., .3), (0., 1., 0.), .2, 1.1) for z in (1., 2.)],
    "CylinderIntersectionCurve": lambda: curves_of(two_pipes(), "CylinderIntersectionCurve"),
    "QuadricIntersectionCurve": lambda: curves_of(cone_and_pipe(), "QuadricIntersectionCurve"),
    "BezierQuadricCurve": lambda: [bezier(z) for z in (.5, .7)],
    "NurbsCurve": lambda: [NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0., z), (1., 1., z), (2., 0., z))) for z in (0., 1.)],
    "CurveOnSurface": lambda: [CurveOnSurface(SHEET, NurbsCurve(1, (0., 0., 1., 1.), ((u, 0.), (u, 1.)))) for u in (.2, .6)],
    "PlaneNurbsCurve": lambda: curves_of(bowl_and_deck(), "PlaneNurbsCurve"),
    "NurbsSurfaceIntersectionCurve": two_sheets}
ON_VERTICES = {"Straight", "Arc", "Spline"}


@functools.lru_cache(None)
def curves(kind):
    made = CURVES[kind]()
    assert {type(curve).__name__ for curve in made} == {kind} and len(made) > 1
    return made


def add(model, curve):
    return model.add_curve(*(model.add_point(*np.asarray(curve.evaluate(t), dtype=float).ravel()) for t in (0., 1.)), curve)


def with_opening(model, over=True):
    """A plate far from the rest, with an opening."""
    face = model.add_plate(model.add_points(((50, 0, 0), (60, 0, 0), (60, 10, 0), (50, 10, 0))))
    model.features.capture_baseline(model)
    d = SketchDefinition({str(k): place for k, place in enumerate(NOTCH if over else INSIDE)}, tuple("0123"))
    sketch = model.features.append("geometry.sketch.plane", parameters=d.to_parameters() | {
        "plane": {"origin": [50, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}})
    model.features.append("geometry.sketch.cut", parameters={"wire_sizes": [4]}, inputs={
        "target": (EntityRef("face", face),),
        "profile": tuple(FeatureOutputRef(sketch.feature_id, key, "edge") for key in sketch_wire_edge_keys(d)[0])})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    return sketch


INSIDE, NOTCH = ((3, 2), (5, 2), (5, 4), (3, 4)), ((3, -1), (5, -1), (5, 4), (3, 4))
MOVED, ACROSS = ((6, -1), (8, -1), (8, 4), (6, 4)), ((3, -1), (5, -1), (5, 11), (3, 11))


def redraw(model, sketch, points):
    model.features.update(sketch.feature_id, parameters=dict(model.features.get(sketch.feature_id).parameters) | {
        "points": {str(k): place for k, place in enumerate(points)}})
    return model.regenerate_features()


def beside(model, edges):
    """What a saved file says of these edges."""
    return [item for item in to_dict(model)["edges"] if item["id"] in edges]


def check_edits(model, edges, steps=(NOTCH, MOVED, ACROSS, NOTCH)):
    faces = {face: to_dict(model)["faces"][k] for k, face in enumerate(sorted(model.faces))}
    sketch, known = with_opening(model, over=False), beside(model, edges)
    for number, points in enumerate(steps):
        report = redraw(model, sketch, points)
        assert report.success, report.diagnostic
        assert beside(model, edges) == known and not model.validate_topology()
        if number % 2 == 0:
            model = from_dict(to_dict(model))
    now = {item["id"]: item for item in to_dict(model)["faces"]}
    assert all(now[face] == item for face, item in faces.items())


def test_every_type_of_curve_that_a_file_holds_is_tried():
    tree = ast.parse(textwrap.dedent(inspect.getsource(serialization.curve_record)))
    names = {node.id for call in ast.walk(tree) if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "isinstance"
             for node in ast.walk(call.args[1]) if isinstance(node, ast.Name)}
    assert names == ON_VERTICES | set(CURVES)


@pytest.mark.parametrize("kind", CURVES)
def test_an_edge_of_any_type_elsewhere_does_not_stop_the_opening(kind):
    model = GeometryModel()
    check_edits(model, [add(model, curves(kind)[0])])


WALLS = {"pipes": two_pipes, "cone and pipe": cone_and_pipe, "bowl cut by a deck": bowl_and_deck}


@pytest.mark.parametrize("name", WALLS)
def test_walls_that_cross_elsewhere_do_not_stop_the_opening(name):
    model = WALLS[name]()
    check_edits(model, sorted(model.edges), (NOTCH, ACROSS))


@pytest.mark.parametrize("kind", CURVES)
def test_a_change_of_such_an_edge_is_seen(kind):
    first, second = curves(kind)[:2]
    model = GeometryModel()
    edge = add(model, first)
    before = _cut_lineage._shapes([], model)
    assert _cut_lineage._shapes([], from_dict(to_dict(model))) == before
    model._edges[edge] = dataclasses.replace(model.edges[edge], curve=second)
    assert _cut_lineage._shapes([], model) != before


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("kind", [kind for kind in CURVES if kind != "NurbsSurfaceIntersectionCurve"])      # no feature can copy that one
def test_an_edit_does_not_undo_a_change_of_such_an_edge(kind, saved):
    """A feature has copied the edge, and somebody has moved the copy without a feature."""
    model = GeometryModel()
    edge = add(model, curves(kind)[0])
    sketch = with_opening(model)
    copy = model.features.append("geometry.copy", inputs={"entities": (EntityRef("edge", edge),)}, parameters={
        "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 40], [0, 0, 0, 1]]})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    assert redraw(model, sketch, MOVED).success
    made, = [ref for ref in model.features.get(copy.feature_id).outputs.values() if ref.kind == "edge"]
    assert type(model.edges[made.id].curve).__name__ == kind
    transform(model, [[1, 0, 0, 0], [0, 1, 0, .25], [0, 0, 1, 0], [0, 0, 0, 1]], [made])
    if saved:
        model = from_dict(to_dict(model))
    before = to_dict(model)["edges"]
    report = redraw(model, sketch, NOTCH)
    assert not report.success and "changed without a feature" in report.diagnostic, report.diagnostic
    assert to_dict(model)["edges"] == before


@pytest.mark.parametrize("kind", [kind for kind in CURVES if kind != "NurbsSurfaceIntersectionCurve"])
def test_a_feature_can_make_such_an_edge(kind):
    """Without any opening: the checksum of what a feature has made knew the same five types."""
    model = GeometryModel()
    edge = add(model, curves(kind)[0])
    model.features.capture_baseline(model)
    copy = model.features.append("geometry.copy", inputs={"entities": (EntityRef("edge", edge),)}, parameters={
        "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 40], [0, 0, 0, 1]]})
    assert model.regenerate_features().success
    saved = to_dict(model)
    model = from_dict(saved)
    assert to_dict(model) == saved
    record = model.features.get(copy.feature_id)
    assert model.features.materialization_checksum(record, model) == record.materialization_checksum
    assert model.regenerate_features().success and to_dict(model)["edges"] == saved["edges"]


def quad(model, points, surface):
    at = model.add_points(points)
    return model.add_face_from_loop([OrientedEdge(model.add_line(at[k], at[(k+1) % 4]), True) for k in range(4)], (0, 1, 2, 3), surface=surface)


def known_shapes():
    """Every type of curve and surface that the checksum knew before, each in a model of its own."""
    made = {}
    for kind in ("NurbsCurve", "CurveOnSurface"):
        model = made[kind] = GeometryModel()
        add(model, curves(kind)[0])
    model = made["Straight, Plane"] = GeometryModel()
    model.add_plate(model.add_points(((0, 0, 0), (4, 0, .5), (4, 3, .5), (0, 3, 0))))
    model = made["Arc, Spline"] = GeometryModel()
    at = model.add_points(((0, 0, 0), (1, .25, 0), (2, 0, 0), (3, 1, .5)))
    model.add_arc(*at[:3])
    model.add_spline(at[0], at[1:3], at[3])
    made["Cylinder"] = cylinder(1.5, 2., circumferential_segments=3)
    made["Cone"] = cone(1.5, .5, 2., circumferential_segments=3)
    made["NurbsSurface"] = bowl()
    for name, surface in (("CoonsSurface", CoonsSurface()), ("RuledSurface", RuledSurface(((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 1))))):
        made[name] = GeometryModel()
        quad(made[name], ((0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)), surface)
    model = made["ExtrudedSurface"] = GeometryModel()
    low, high = (model.add_points(((0, y, 0), (.5, y, .25), (1, y, 0))) for y in (0, 1))
    model.add_face_from_loop([
        OrientedEdge(model.add_spline(low[0], low[1:2], low[2]), True), OrientedEdge(model.add_line(low[2], high[2]), True),
        OrientedEdge(model.add_spline(high[0], high[1:2], high[2]), False), OrientedEdge(model.add_line(low[0], high[0]), False)],
        (0, 1, 2, 3), surface=ExtrudedSurface(BezierDirectrix(((0, 0, 0), (.5, 0, .25), (1, 0, 0))), (0, 1, 0)))
    return made


# As ANYgeometry 5ea633d6 stored them in saved models.
KNOWN = {
    "NurbsCurve": "73f1945d488b2006f15a8274394859af",
    "CurveOnSurface": "07490f0c21fc8715c42e53b588d66e17",
    "Straight, Plane": "ebf3cc7576100a73f0cba1c581077166",
    "Arc, Spline": "71d7760712dc93ea65fd05e7c864fb66",
    "Cylinder": "82499d556e24346618c8c56423930b3c",
    "Cone": "48de04b3f914d8a41197a193fcfad678",
    "NurbsSurface": "3c28d0f6dba58e5cf0f2c273bce59dab",
    "CoonsSurface": "47c514c8bef5f0e9f2d02be78d8a57ed",
    "RuledSurface": "c008e80ba7b8d27de3784fc787f12539",
    "ExtrudedSurface": "7daf6cdcb23ab205428724c2e681bef8",
}


def test_checksums_of_saved_models_keep_their_value():
    made = {name: _cut_lineage._shapes([], model)["rest"] for name, model in known_shapes().items()}
    assert made == KNOWN
