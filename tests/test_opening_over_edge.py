"""A drawn opening that crosses a plate's edge cuts only the part on the plate (owner, 2026-12-30)."""
import json
import math

import numpy as np
import pytest

from anygeometry import (EntityRef, FeatureOutputRef, GeometryError, GeometryModel, OrientedEdge, Plane,
                         SketchDefinition, SketchEntity, SketchWire, apply_sketch_cut, from_dict, plane_sketch_plane,
                         materialize_sketch_on_plane, sketch_wire_edge_keys, to_dict)
from anygeometry.operations import trim_face

shapely = pytest.importorskip("shapely")
from shapely.geometry import Point, Polygon, box  # noqa: E402

SIDE = 10.
PLATE = box(0, 0, SIDE, SIDE)
LOOSE = "cut_opening_edge"


# --- outlines: each gives a list of ('line', points) or ('arc', start, via, end), and its shape for shapely ---------------------
def polygon(*points):
    return [("line", a, b) for a, b in zip(points, points[1:] + points[:1])], Polygon(points)


def rectangle(x0, y0, x1, y1):
    return polygon((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def circle(x, y, r, turn=.2, arcs=4):
    at = lambda i: (x+r*math.cos(turn+math.pi*i/arcs), y+r*math.sin(turn+math.pi*i/arcs))
    return ([("arc", at(2*i), at(2*i+1), at(2*i+2)) for i in range(arcs)], ("circle", x, y, r))


def slot(x, y, half, r, angle=0.):
    """A slot with its axis at ``angle`` through (x, y), ``half`` from the middle to a round end's centre."""
    c, s = math.cos(angle), math.sin(angle)
    at = lambda u, v: (x+u*c-v*s, y+u*s+v*c)
    return ([("line", at(-half, -r), at(half, -r)), ("arc", at(half, -r), at(half+r, 0), at(half, r)),
             ("line", at(half, r), at(-half, r)), ("arc", at(-half, r), at(-half-r, 0), at(-half, -r))],
            ("slot", at(-half, 0), at(half, 0), r))


def cut_area(shape, plate=PLATE):
    """The area of the plate in the opening, by shapely; round parts with 4 x 20000 chords (relative error 1e-9)."""
    if isinstance(shape, tuple):
        from shapely.geometry import LineString
        shape = (Point(shape[1], shape[2]).buffer(shape[3], quad_segs=20000) if shape[0] == "circle" else
                 LineString(shape[1:3]).buffer(shape[3], quad_segs=20000))
    return shape.intersection(plate).area


def plate(points=((0, 0), (SIDE, 0), (SIDE, SIDE), (0, SIDE)), place=lambda x, y: (x, y, 0.)):
    model = GeometryModel()
    return model, model.add_plate(model.add_points([place(*p) for p in points]))


def draw(model, outline, place=lambda x, y: (x, y, 0.)):
    """The outline as edges that share their vertices, as a sketch makes them."""
    curves, ids, edges = outline[0], {}, []

    def vertex(p):
        key = (round(p[0], 9), round(p[1], 9))
        if key not in ids:
            ids[key] = model.add_point(*place(*p))
        return ids[key]
    for kind, *points in curves:
        if kind == "line":
            edges.append(model.add_line(vertex(points[0]), vertex(points[1])))
        else:
            edges.append(model.add_arc(vertex(points[0]), model.add_point(*place(*points[1])), vertex(points[2])))
    return edges


def area(model, face):
    """Green's formula on the stored edges, exact for lines and circles up to rounding; independent of the kernel."""
    def loop_area(loop):
        total = 0.
        for use in loop:
            edge = model.edges[use.edge]
            a, b = (np.asarray(model.vertex_position(v))[:2] for v in (edge.start, edge.end))
            part = .5*(a[0]*b[1]-a[1]*b[0])
            via = getattr(edge.curve, "via_vertex", None)
            if via is not None:
                m = np.asarray(model.vertex_position(via))[:2]
                d = 2*((a-m)[0]*(b-m)[1]-(a-m)[1]*(b-m)[0])
                p, q = a-m, b-m
                centre = m+np.array([q[1]*(p@p)-p[1]*(q@q), p[0]*(q@q)-q[0]*(p@p)])/d
                radius = np.linalg.norm(a-centre)
                angles = [math.atan2(*(w-centre)[::-1]) for w in (a, m, b)]
                sweep = (angles[2]-angles[0]) % (2*math.pi)
                if (angles[1]-angles[0]) % (2*math.pi) > sweep:
                    sweep -= 2*math.pi
                part += .5*radius**2*(sweep-math.sin(sweep))
            total += part if use.forward else -part
        return total
    record = model.faces[face]
    outer = loop_area(record.loop)
    return abs(outer)-sum(abs(loop_area(hole)) for hole in record.holes)


def content(model):
    """The saved model without the counters of numbers that are never used again."""
    return {key: value for key, value in to_dict(model).items() if key not in ("id_state", "checksum")}


def reload(model):
    saved = json.dumps(to_dict(model))
    copy = from_dict(json.loads(saved))
    assert json.dumps(to_dict(copy)) == saved
    return copy


def pieces(model, face):
    return tuple(ref.id for ref in model.resolve_ref(EntityRef("face", face)))


def check_cut(model, face, shape, count, plate_shape=PLATE):
    made = pieces(model, face)
    assert len(made) == count
    assert not model.validate_topology()
    assert sum(area(model, item) for item in made) == pytest.approx(plate_shape.area-cut_area(shape, plate_shape), abs=2e-7)
    return made


CASES = {
    "rectangle-edge": (rectangle(4, -1, 6, 1), 1),
    "rectangle-corner": (rectangle(9, 9, 11, 11), 1),
    "rectangle-across": (rectangle(4, -1, 6, 11), 2),
    "rectangle-two-corners": (rectangle(-1, -1, 11, 2), 1),
    "polygon-edge": (polygon((3, -1), (7, -.5), (5, 3)), 1),
    "polygon-corner": (polygon((8, 11), (9, 8.5), (12, 9)), 1),
    "polygon-across": (polygon((-1, 3), (11, 6), (11, 7), (-1, 5)), 2),
    "polygon-twice-over-one-edge": (polygon((2, -1), (8, -1), (8, 2), (7, 2), (7, -.5), (3, -.5), (3, 2), (2, 2)), 1),
    "circle-edge": (circle(5, 0, 1), 1),
    "circle-edge-joints-on-the-edge": (circle(5, 0, 1, 0.), 1),
    "circle-corner": (circle(10, 10, 1), 1),
    "circle-corner-joints-on-the-edge": (circle(10, 10, 1, 0.), 1),
    "circle-little-over": (circle(5, .999, 1, math.radians(11.25)), 1),
    "circle-little-in": (circle(5, -.999, 1, math.radians(11.25)), 1),
    "circle-across": (circle(5, 5, 5.5, .1), 4),
    "slot-edge": (slot(5, 0, 1, .5, math.pi/2), 1),
    "slot-along-edge": (slot(5, 0, 1, .5), 1),
    "slot-corner": (slot(10, 10, 1, .5, math.pi/4), 1),
    "slot-across": (slot(5, 5, 7, .5, .3), 2),
}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name", [name for name, (_outline, count) in CASES.items() if count])
def test_only_the_part_on_the_plate_is_cut(name, reverse):
    outline, count = CASES[name]
    model, face = plate()
    edges = draw(model, outline)
    before = {edge: model.edges[edge] for edge in edges}
    normal = model.face_normal(face, .5, .5)
    result = apply_sketch_cut(model, face, [edges[::-1] if reverse else edges])
    made = check_cut(model, face, outline[1], count)
    assert {ref.id for ref in result.values()} == set(made)
    assert set(result) == ({"face"} if count == 1 else {f"face/{i}" for i in range(count)})
    assert (made == (face,)) == (count == 1)          # one piece keeps the face
    assert {edge: model.edges[edge] for edge in edges} == before     # the sketch keeps its lines
    for item in made:
        support = model.faces[item].surface
        assert isinstance(support, Plane) and support.normal @ normal > .999
    assert pieces(reload(model), face) == made


CASES_PLACES = [lambda x, y: (3+.6*x, 2+y, 5+.8*x), lambda x, y: (1000+y, -500+x, 30.), lambda x, y: (.8*x-.6*y, .6*x+.8*y, 0.)]


@pytest.mark.parametrize("place", CASES_PLACES)
@pytest.mark.parametrize("name", ["rectangle-across", "circle-edge", "circle-corner", "slot-across"])
def test_any_place_and_direction(name, place):
    outline, count = CASES[name]
    model, face = plate(place=place)
    apply_sketch_cut(model, face, [draw(model, outline, place)])
    made = pieces(model, face)
    assert len(made) == count and not model.validate_topology()
    flat, same = plate()
    apply_sketch_cut(flat, same, [draw(flat, outline)])
    origin = np.asarray(place(0, 0))
    axes = np.asarray([np.asarray(place(1, 0))-origin, np.asarray(place(0, 1))-origin])
    turned = GeometryModel()
    turned.restore_topology(model.topology_snapshot())
    total = 0.
    for item in made:
        # back to the plane, and measured there
        for use in (u for loop in (model.faces[item].loop, *model.faces[item].holes) for u in loop):
            edge = turned.edges[use.edge]
            assert edge.start != edge.end
        local = lambda v: axes @ (np.asarray(model.vertex_position(v))-origin)
        copy = _FlatView(model, local)
        total += area(copy, item)
    assert total == pytest.approx(sum(area(flat, item) for item in pieces(flat, same)), abs=1e-7)


class _FlatView:
    def __init__(self, model, local):
        self.faces, self.edges, self.vertex_position = model.faces, model.edges, local


def test_plate_with_round_sides_and_a_piece_of_two_edges():
    model = GeometryModel()
    ring = draw(model, circle(5, 5, 3, 0., 2))
    ring = [OrientedEdge(edge, True) for edge in ring]
    first, second = (model.split_edge(item.edge, .5)[1] for item in ring)
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in (*first, *second)],
                                    surface=Plane((2, 2, 0), (6, 0, 0), (0, 6, 0)))
    # across, with corners outside: each side of it cuts off one segment of the disc
    outline = rectangle(4.5, 1, 5.5, 9)
    apply_sketch_cut(model, face, [draw(model, outline)])
    check_cut(model, face, outline[1], 2, Point(5, 5).buffer(3, quad_segs=20000))
    assert all(len(model.faces[item].loop) >= 3 for item in pieces(model, face))


def test_the_neighbour_plate_and_the_beam_on_the_edge_stay():
    model = GeometryModel()
    v = model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (10, 0, 3), (0, 0, 3)])
    shared, *rest = (model.add_line(v[a], v[b]) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 0)))
    deck, web = model.add_face([shared, *rest[:3]]), model.add_face([shared, *rest[3:]])
    beam = model.add_member((shared,), name="flange")
    length = model.edge_length(shared)
    apply_sketch_cut(model, deck, [draw(model, rectangle(4, -1, 6, 1))])
    assert not model.validate_topology()
    parts = [ref.id for ref in model.resolve_ref(EntityRef("edge", shared))]
    assert len(parts) == 3
    assert [model.member_edge_uses[i].edge_id for i in model.members[beam].edge_use_ids] == parts
    assert sum(model.edge_length(item) for item in parts) == pytest.approx(length)
    assert {use.edge for use in model.faces[web].loop} >= set(parts)
    assert [deck in model.faces_using_edge(item) for item in parts] == [True, False, True]
    assert not any(LOOSE in model.tags_for(EntityRef("edge", item)) for item in parts)      # the web still uses it


def test_edges_without_a_plate_are_marked():
    model, face = plate()
    side = [use.edge for use in model.faces[face].loop]
    apply_sketch_cut(model, face, [draw(model, rectangle(4, -1, 6, 1))])
    parts = [ref for ref in model.resolve_ref(EntityRef("edge", side[0]))]
    assert [LOOSE in model.tags_for(ref) for ref in parts] == [False, True, False]
    assert [bool(model.faces_using_edge(ref.id)) for ref in parts] == [True, False, True]


def test_the_same_sketch_cuts_two_plates_that_share_an_edge():
    model = GeometryModel()
    v = model.add_points([(0, -5, 0), (10, -5, 0), (10, 0, 0), (0, 0, 0), (10, 5, 0), (0, 5, 0)])
    shared, *rest = (model.add_line(v[a], v[b]) for a, b in ((3, 2), (3, 0), (0, 1), (1, 2), (2, 4), (4, 5), (5, 3)))
    low, high = model.add_face([shared, *rest[:3]]), model.add_face([shared, *rest[3:]])
    edges = draw(model, circle(5, 0, 1))
    apply_sketch_cut(model, low, [edges])
    apply_sketch_cut(model, high, [edges])
    assert not model.validate_topology()
    assert area(model, low) == pytest.approx(50-math.pi/2) and area(model, high) == pytest.approx(50-math.pi/2)
    shared = {u.edge for u in model.faces[low].loop} & {u.edge for u in model.faces[high].loop}
    assert len(shared) == 2                                         # still joined on both sides of the opening


def test_sheet_group_tag_and_metadata_on_all_pieces():
    model, face = plate()
    sheet = model.add_sheet((face,), name="deck")
    model.add_to_group("mine", [EntityRef("face", face)])
    model.tag(EntityRef("face", face), "steel")
    model.set_face_metadata(face, {"thickness": 12})
    apply_sketch_cut(model, face, [draw(model, rectangle(4, -1, 6, 11))])
    made = pieces(model, face)
    assert len(made) == 2
    # a sheet hangs together, so the second piece has its own, in the same part and with the same name
    sheets = [next(record for record in model.sheets.values() if item in [model.face_uses[i].face_id for i in record.face_use_ids])
              for item in made]
    assert sheets[0].id == sheet and len(set(record.id for record in sheets)) == 2
    assert {(record.part_id, record.name) for record in sheets} == {(model.sheets[sheet].part_id, "deck")}
    assert not model.validate_topology() and reload(model)
    assert {ref.id for ref in model.group("mine")} == set(made)
    assert all("steel" in model.tags_for(EntityRef("face", item)) for item in made)
    assert all(model.faces[item].metadata["thickness"] == 12 for item in made)


def test_opening_over_an_existing_hole_joins_it():
    model, face = plate()
    apply_sketch_cut(model, face, [draw(model, circle(5, 5, 1))])
    outline = rectangle(5, 4.5, 8, 5.5)
    apply_sketch_cut(model, face, [draw(model, outline)])
    cut = outline[1].union(Point(5, 5).buffer(1, quad_segs=20000))
    assert area(model, face) == pytest.approx(100-cut.area, abs=1e-7)
    assert len(model.faces[face].holes) == 1 and not model.validate_topology()


def test_opening_from_a_hole_over_the_edge_and_round_a_hole():
    model, face = plate()
    apply_sketch_cut(model, face, [draw(model, circle(5, 5, 1)), draw(model, rectangle(1, 1, 2, 2))])
    apply_sketch_cut(model, face, [draw(model, rectangle(4.5, -1, 5.5, 5))])
    assert len(model.faces[face].holes) == 1 and not model.validate_topology()
    apply_sketch_cut(model, face, [draw(model, rectangle(.5, .5, 2.5, 2.5))])      # round the other hole
    assert len(model.faces[face].holes) == 1 and not model.validate_topology()
    cut = Point(5, 5).buffer(1, quad_segs=20000).union(box(4.5, 0, 5.5, 5)).union(box(.5, .5, 2.5, 2.5))
    assert area(model, face) == pytest.approx(100-cut.area, abs=1e-7)


def test_several_openings_in_one_cut_and_holes_go_to_their_piece():
    model, face = plate()
    apply_sketch_cut(model, face, [draw(model, circle(8, 8, .5)), draw(model, circle(2, 8, .5))])
    apply_sketch_cut(model, face, [draw(model, rectangle(4, -1, 6, 11)), draw(model, circle(0, 5, 1)),
                                   draw(model, circle(8, 5, .5))])
    made = pieces(model, face)
    assert sorted(len(model.faces[item].holes) for item in made) == [1, 2]
    assert not model.validate_topology()
    assert sum(area(model, item) for item in made) == pytest.approx(80-math.pi*(3*.25+.5))


def test_a_side_on_the_edge_gives_a_notch():
    model, face = plate()
    apply_sketch_cut(model, face, [draw(model, rectangle(4, 0, 6, 1))])
    check_cut(model, face, box(4, 0, 6, 1), 1)
    model, face = plate()
    apply_sketch_cut(model, face, [draw(model, rectangle(0, 0, 2, 10))])          # a whole side of the plate
    check_cut(model, face, box(0, 0, 2, 10), 1)


def spline_outline(model, points):
    d = SketchDefinition({str(i): p for i, p in enumerate(points)}, version=2, entities=(
        SketchEntity("curve", "nurbs", tuple(map(str, range(len(points)))), closed=True),),
        wires=(SketchWire("hole", ("curve",), True),))
    out = materialize_sketch_on_plane(model, plane_sketch_plane((0, 0, 0), (0, 0, 1), (1, 0, 0)), d)
    return [out[key].id for key in sketch_wire_edge_keys(d)[0]]


@pytest.mark.parametrize("outline, reason", [
    (rectangle(-1, -1, 11, 11), "whole plate"),
    (rectangle(0, 0, 10, 10), "whole plate"),
    (circle(5, 5, 8), "whole plate"),
    (rectangle(20, 20, 21, 21), "does not cut"),
    (rectangle(4, -2, 6, 0), "does not cut"),                 # beside the plate, a side on its edge
    (circle(5, -1, 1, math.radians(11.25)), "in a point"),    # touches from outside
    (circle(5, 1, 1, math.radians(11.25)), "in a point"),     # touches from inside
    (circle(5, 1, 1, 0.), "in a point"),
    (polygon((5, 0), (6, 1), (4, 1)), "in a point"),
    (polygon((5, 10), (3, -1), (7, -1)), "in a point"),       # two pieces that hang together in one point
])
def test_refused_by_name_and_nothing_changes(outline, reason):
    model, face = plate()
    edges = draw(model, outline)
    before = content(model)
    with pytest.raises(GeometryError, match=reason):
        apply_sketch_cut(model, face, [edges])
    assert content(model) == before


def test_an_opening_that_touches_a_hole_and_an_edge_is_refused():
    model, face = plate()
    apply_sketch_cut(model, face, [draw(model, circle(3, 0, 2, .7))])
    with pytest.raises(GeometryError, match="can't be divided along the opening|in a point"):
        apply_sketch_cut(model, face, [draw(model, circle(0, 0, 1, .3))])        # both meet the edge in (1, 0)


def test_opening_in_a_hole_and_openings_that_meet_are_refused():
    model, face = plate()
    apply_sketch_cut(model, face, [draw(model, circle(5, 5, 2))])
    with pytest.raises(GeometryError, match="does not cut"):
        apply_sketch_cut(model, face, [draw(model, rectangle(4.5, 4.5, 5.5, 5.5))])
    with pytest.raises(GeometryError, match="does not cut"):      # one of two cuts nothing
        apply_sketch_cut(model, face, [draw(model, rectangle(4.5, 4.5, 5.5, 5.5)), draw(model, circle(0, 5, 1))])
    with pytest.raises(GeometryError, match="intersect or touch"):
        apply_sketch_cut(model, face, [draw(model, circle(0, 5, 1)), draw(model, circle(0, 6, 1))])
    with pytest.raises(GeometryError, match="another opening"):
        apply_sketch_cut(model, face, [draw(model, circle(0, 5, 1)), draw(model, circle(0, 5, .5))])
    with pytest.raises(GeometryError, match="intersect"):         # crosses itself outside the plate
        apply_sketch_cut(model, face, [draw(model, polygon((4, 1), (5, -2), (4, -2), (5, 1)))])


def test_nurbs_outline_over_an_edge_is_refused_by_name():
    model, face = plate()
    edges = spline_outline(model, [(3, -1), (7, -1), (7, 3), (3, 3)])
    before = content(model)
    with pytest.raises(GeometryError, match="lines and circular arcs"):
        apply_sketch_cut(model, face, [edges])
    assert content(model) == before


def features(points):
    model, face = plate()
    model.features.capture_baseline(model)
    d = SketchDefinition({str(i): p for i, p in enumerate(points)}, tuple(map(str, range(len(points)))))
    parameters = d.to_parameters() | {"plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}}
    sketch = model.features.append("geometry.sketch.plane", parameters=parameters)
    keys = sketch_wire_edge_keys(d)[0]
    cut = model.features.append(
        "geometry.sketch.cut", parameters={"wire_sizes": [len(keys)], "wire_ids": [], "sketch_feature_id": sketch.feature_id},
        inputs={"target": (EntityRef("face", face),),
                "profile": tuple(FeatureOutputRef(sketch.feature_id, key, "edge") for key in keys)})
    return model, face, sketch, cut


INSIDE, EDGE, ACROSS = (((4, 4), (6, 4), (6, 6), (4, 6)), ((4, -1), (6, -1), (6, 1), (4, 1)), ((4, -1), (6, -1), (6, 11), (4, 11)))


@pytest.mark.parametrize("steps", [(INSIDE, EDGE, ACROSS), (ACROSS, EDGE, INSIDE), (EDGE, ACROSS, INSIDE, ACROSS), (ACROSS, ACROSS)])
def test_the_sketch_can_be_edited_and_everything_is_saved(steps):
    model, face, sketch, cut = features(steps[0])
    seen = []
    for number, points in enumerate(steps):
        if number:
            record = model.features.get(sketch.feature_id)
            model.features.update(sketch.feature_id, parameters=dict(record.parameters) | {
                "points": {str(i): p for i, p in enumerate(points)}})
        report = model.regenerate_features()
        assert report.success, report
        made = pieces(model, face)
        assert len(made) == (2 if points is ACROSS else 1)
        assert sum(area(model, item) for item in made) == pytest.approx(100-cut_area(Polygon(points)))
        assert not model.validate_topology()
        assert {ref.id for ref in model.features.get(cut.feature_id).outputs.values()} == set(made)
        for old in seen:                                    # every earlier piece leads to what is there now
            assert set(pieces(model, old)) <= set(made)
        seen.extend(made)
        copy = reload(model)
        assert pieces(copy, face) == made
        assert copy.regenerate_features().success


def authored(points, wires=1):
    """The plate and its corners are features too, as ANYfem makes them, with a plate beside it on the same edge."""
    model = GeometryModel()
    model.features.capture_baseline(model)
    corners = [(0, 0, 0), (SIDE, 0, 0), (SIDE, SIDE, 0), (0, SIDE, 0), (SIDE, 0, -3), (0, 0, -3)]
    at = [FeatureOutputRef(model.features.append("geometry.point", parameters={"position": list(p)}).feature_id, "point", "vertex")
          for p in corners]
    line = [FeatureOutputRef(model.features.append("geometry.line", inputs={"start": (at[a],), "end": (at[b],)}).feature_id,
                             "edge", "edge") for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 0))]
    deck = model.features.append("geometry.face", inputs={"edges": tuple(line[:4])})
    web = model.features.append("geometry.face", inputs={"edges": (line[0], *line[4:])})
    d = SketchDefinition({str(i): p for i, p in enumerate(points)}, tuple(map(str, range(len(points)))))
    parameters = d.to_parameters() | {"plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}}
    sketch = model.features.append("geometry.sketch.plane", parameters=parameters)
    keys = sketch_wire_edge_keys(d)[0]
    cut = model.features.append(
        "geometry.sketch.cut", parameters={"wire_sizes": [len(keys)], "wire_ids": [], "sketch_feature_id": sketch.feature_id},
        inputs={"target": (FeatureOutputRef(deck.feature_id, "face", "face"),),
                "profile": tuple(FeatureOutputRef(sketch.feature_id, key, "edge") for key in keys)})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    return model, line[0], deck, web, sketch, cut


def redraw(model, sketch, points):
    record = model.features.get(sketch.feature_id)
    model.features.update(sketch.feature_id, parameters=dict(record.parameters) | {
        "points": {str(i): p for i, p in enumerate(points)}})
    return model.regenerate_features()


def now(model, feature, key="face"):
    return tuple(ref.id for ref in model.resolve_ref(model.features.get(feature.feature_id).outputs[key]))


@pytest.mark.parametrize("steps", [(INSIDE, EDGE, ACROSS), (ACROSS, EDGE, INSIDE), (EDGE, ACROSS, INSIDE, ACROSS), (ACROSS, ACROSS),
                                   (EDGE, tuple((x+2, y) for x, y in EDGE), tuple((x+5, y) for x, y in EDGE), EDGE)])
def test_edits_with_an_authored_plate_and_a_plate_beside_it(steps):
    model, shared, deck, web, sketch, cut = authored(steps[0])
    shared_line = model.features.get(shared.feature_id)
    names = {}
    for number, points in enumerate(steps):
        if number:
            report = redraw(model, sketch, points)
            assert report.success, report.diagnostic
        made = now(model, deck)
        if not number:
            model.add_sheet((made[0],), name="deck")
            beam = model.add_member(now(model, shared_line, "edge"), name="beam")
        assert {name for name in (record.name for record in model.sheets.values())} == {"deck"}
        assert sum(len(record.face_use_ids) for record in model.sheets.values()) == (
            1 if points is not ACROSS or steps[0] is ACROSS else 2)
        assert sum(area(model, item) for item in made) == pytest.approx(100-cut_area(Polygon(points)))
        assert len(made) == (2 if points is ACROSS else 1) and not model.validate_topology()
        parts = now(model, shared_line, "edge")
        uses = [model.member_edge_uses[i] for i in model.members[beam].edge_use_ids]
        assert [use.edge_id for use in uses] == list(parts)
        assert [use.parent_range.length for use in uses] == pytest.approx([model.edge_length(edge)/SIDE for edge in parts])
        assert len(parts) == (1 if points is INSIDE else 2 if max(points)[0] > SIDE else 3)
        assert {use.edge for use in model.faces[now(model, web)[0]].loop} >= set(parts)
        assert not any(LOOSE in tags for reference, tags in model._tags.items() if model.faces_using_edge(reference.id))
        # a name given to one piece or edge part goes to what is in its place
        for name, items in names.items():
            assert {ref.id for ref in model.group(name)} == items(made, parts), (name, number)
        names = {}
        if number+1 < len(steps):
            after = steps[number+1]
            for i, item in enumerate(made):
                model.add_to_group(f"piece {number}.{i}", [EntityRef("face", item)])
                names[f"piece {number}.{i}"] = (
                    (lambda new, _parts, i=i: {new[i]}) if points is ACROSS and after is ACROSS else lambda new, _parts: set(new))
            if len(parts) == 3 and after not in (INSIDE,) and max(x for x, _y in after) < SIDE:
                for i, item in enumerate(parts):
                    model.add_to_group(f"edge {number}.{i}", [EntityRef("edge", item)])
                    names[f"edge {number}.{i}"] = lambda _new, now_parts, i=i: {now_parts[i]}
        reload(model)


def test_a_cut_on_a_piece_that_an_edit_takes_away_is_refused():
    model, _shared, _deck, _web, sketch, cut = authored(ACROSS)
    second = SketchDefinition({"0": (7, 7), "1": (8, 7), "2": (8, 8), "3": (7, 8)}, tuple("0123"))
    other = model.features.append("geometry.sketch.plane", parameters=second.to_parameters() | {
        "plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}})
    model.features.append(
        "geometry.sketch.cut", parameters={"wire_sizes": [4], "wire_ids": [], "sketch_feature_id": other.feature_id},
        inputs={"target": (FeatureOutputRef(cut.feature_id, "face/1", "face"),),
                "profile": tuple(FeatureOutputRef(other.feature_id, key, "edge") for key in sketch_wire_edge_keys(second)[0])})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    assert redraw(model, sketch, tuple((x-1, y) for x, y in ACROSS)).success            # still two pieces
    assert sum(len(face.holes) for face in model.faces.values()) == 1
    before = content(model)
    report = redraw(model, sketch, EDGE)
    assert not report.success and "piece of the plate" in report.diagnostic
    after = content(model)
    assert {key for key in before if before[key] != after[key]} <= {"features", "revision"}        # the edited numbers only


def test_declared_joints_stay_where_two_plates_are_left():
    from anygeometry.joint_edges import declare_joint_edge, query_joint_edge
    model = GeometryModel()
    v = model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (10, 0, 3), (0, 0, 3), (10, 0, -3), (0, 0, -3)])
    shared, *rest = (model.add_line(v[a], v[b]) for a, b in (
        (0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 0), (1, 6), (6, 7), (7, 0)))
    deck, *webs = (model.add_face([shared, *rest[i:i+3]]) for i in (0, 3, 6))
    sheets = [model.add_sheet((face,), name=str(face)) for face in (deck, *webs)]
    declare_joint_edge(model, shared, 1e-9)
    apply_sketch_cut(model, deck, [draw(model, rectangle(4, -1, 6, 11))])
    assert not model.validate_topology()
    assert len(model.sheets) == 4
    parts = [ref.id for ref in model.resolve_ref(EntityRef("edge", shared))]
    assert [len(model.sheets_using_edge(edge)) for edge in parts] == [3, 2, 3]
    for edge in parts:
        joint = query_joint_edge(model, edge)
        assert joint.declared and {sheet.id for sheet in joint.sheets} == set(model.sheets_using_edge(edge))
    assert sheets[0] in model.sheets_using_edge(parts[0]) and sheets[0] not in model.sheets_using_edge(parts[2])
    reload(model)


def test_a_slot_inside_a_turned_plate():
    """The smooth corner of a slot was taken for a crossing of its own lines in some directions."""
    place = CASES_PLACES[2]
    model, face = plate(place=place)
    apply_sketch_cut(model, face, [draw(model, slot(5, 5, 3.4, .5, .3), place)])
    assert len(model.faces[face].holes) == 1


# --- openings inside stay as they were ------------------------------------------------------------------------------------------
def test_an_opening_inside_does_not_take_the_new_way(monkeypatch):
    import anygeometry._opening_over_edge as new

    def never(*_args, **_kwargs):
        raise AssertionError("an opening inside the plate took the new way")
    monkeypatch.setattr(new, "cut_over_edge", never)
    for outline in (rectangle(4, 4, 6, 6), circle(5, 5, 1), slot(5, 5, 1, .5)):
        model, face = plate()
        edges = draw(model, outline)
        assert apply_sketch_cut(model, face, [edges]) == {"face": EntityRef("face", face)}
        assert {use.edge for use in model.faces[face].holes[0]} == set(edges)


# --- trim_face ------------------------------------------------------------------------------------------------------------------
def finished_hole(model, outline, backwards):
    edges = draw(model, outline)
    return [OrientedEdge(e, False) for e in reversed(edges)] if backwards else [OrientedEdge(e, True) for e in edges]


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("out", [1e-6, 1e-3, 1e-2, .05, 1.])
def test_trim_face_refuses_a_hole_over_the_edge(out, backwards):
    model, face = plate()
    hole = finished_hole(model, circle(5, 1-out, 1, math.radians(11.25)), backwards)
    before = content(model)
    with pytest.raises(GeometryError, match="hole 0 crosses the edge of face"):
        trim_face(model, face, (hole,))
    assert content(model) == before


def test_trim_face_refuses_a_straight_side_that_dips_over_a_round_edge():
    model = GeometryModel()
    ring = [OrientedEdge(edge, True) for edge in draw(model, circle(5, 5, 3, 0., 4))]
    face = model.add_face_from_loop(ring)
    # joint ends and middles inside: only the arcs of the hole near 11.25 degrees reach out
    hole = finished_hole(model, circle(5.5, 5, 2.501, math.radians(17)), False)
    with pytest.raises(GeometryError, match="crosses the edge"):
        trim_face(model, face, (hole,))


@pytest.mark.parametrize("gap", [1e-6, 1e-3, .5])
def test_trim_face_still_takes_holes_inside(gap):
    model, face = plate()
    hole = finished_hole(model, circle(5, 1+gap, 1, math.radians(11.25)), False)
    assert trim_face(model, face, (hole, finished_hole(model, rectangle(1, 6, 3, 8), False))) == face
    assert len(model.faces[face].holes) == 2


def test_only_a_cut_over_an_edge_is_replayed_by_the_new_rules():
    from anygeometry._cut_lineage import crosses
    for points, over in ((INSIDE, False), (EDGE, True), (ACROSS, True), (((-1, 9), (1, 11), (-1, 11)), True),
                         (((8, -1), (11, 2), (11, -1)), True)):
        model, *_rest = features(points)
        assert model.regenerate_features().success or points == ((-1, 9), (1, 11), (-1, 11))
        if model.features.records[-1].outputs:
            assert crosses(model.features.records, model) is over
