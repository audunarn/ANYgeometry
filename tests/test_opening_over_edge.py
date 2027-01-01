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
    assert [LOOSE in model.tags_for(EntityRef("edge", item)) for item in parts] == [False, True, False]   # though the web uses it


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
            part = None
            for item in made:
                sheet = model.add_sheet((item,), name="deck", part_id=part)
                part = model.sheets[sheet].part_id
            beam = model.add_member(now(model, shared_line, "edge"), name="beam")
        assert {name for name in (record.name for record in model.sheets.values())} == {"deck"}
        assert sum(len(record.face_use_ids) for record in model.sheets.values()) == (
            2 if points is ACROSS else 1)
        assert sum(area(model, item) for item in made) == pytest.approx(100-cut_area(Polygon(points)))
        assert len(made) == (2 if points is ACROSS else 1) and not model.validate_topology()
        parts = now(model, shared_line, "edge")
        uses = [model.member_edge_uses[i] for i in model.members[beam].edge_use_ids]
        assert [use.edge_id for use in uses] == list(parts)
        assert [use.parent_range.length for use in uses] == pytest.approx([model.edge_length(edge)/SIDE for edge in parts])
        assert len(parts) == (1 if points is INSIDE else 2 if max(points)[0] > SIDE else 3)
        assert {use.edge for use in model.faces[now(model, web)[0]].loop} >= set(parts)
        beside = {use.edge for item in made for use in model.faces[item].loop}
        assert [LOOSE in model.tags_for(EntityRef("edge", part)) for part in parts] == [part not in beside for part in parts]
        # a name given to one piece or edge part goes to what is in its place
        for name, items in names.items():
            assert {ref.id for ref in model.group(name)} == items(made, parts), (name, number)
            model.remove_group(name)                                # on one part only it would stop the next edit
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
    with pytest.raises(GeometryError, match="hole 0 is not strictly inside face"):
        trim_face(model, face, (hole,))
    assert content(model) == before


def test_trim_face_refuses_a_straight_side_over_an_edge_that_curves_into_the_plate():
    model = GeometryModel()
    top = [("line", (0, 0), (10, 0)), ("line", (10, 0), (10, 10)), ("arc", (10, 10), (5, 9), (0, 10)), ("line", (0, 10), (0, 0))]
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in draw(model, (top, None))])
    # the corners of the hole are 0.13 inside; its straight top is over the round edge between them
    with pytest.raises(GeometryError, match="crosses the edge of the face"):
        trim_face(model, face, (finished_hole(model, rectangle(3, 6, 7, 9.02), False),))
    assert trim_face(model, face, (finished_hole(model, rectangle(3, 6, 7, 8.98), False),)) == face


def test_trim_face_refuses_a_round_side_that_reaches_farthest_out_beside_its_middle():
    """At a corner that points into the plate; the middle of the part that is outside lies within the tolerance."""
    model, face = plate(((0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)))
    for over in (1.8e-9, 1.002e-9):                              # over both edges, and the tolerance is 1e-9
        hole = finished_hole(model, circle(3.95, 3.5, math.hypot(.05+over, .5+over)), False)
        with pytest.raises(GeometryError, match="crosses the edge of the face"):
            trim_face(model, face, (hole,))
    hole = finished_hole(model, circle(3.95, 3.5, math.hypot(.05-1e-6, .5-1e-6)), False)
    assert trim_face(model, face, (hole,)) == face


def test_trim_face_refuses_a_round_side_over_a_round_edge():
    model = GeometryModel()
    ring = [OrientedEdge(edge, True) for edge in draw(model, circle(5, 5, 3, 0., 4))]
    face = model.add_face_from_loop(ring)
    # joint ends and middles inside: only the arcs of the hole near 11.25 degrees reach out
    hole = finished_hole(model, circle(5.5, 5, 2.501, math.radians(17)), False)
    with pytest.raises(GeometryError, match="crosses the edge of the face"):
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


# --- punch_hole: it makes a whole hole or refuses ---------------------------------------------------------------------------------
@pytest.mark.parametrize("over", [1e-4, 1e-3, 1e-2, .1])
def test_punch_hole_refuses_a_hole_over_a_slanted_edge(over):
    from anygeometry.operations import punch_hole
    model, face = plate(((0, 0), (10, 0), (7, 10), (2, 10)))
    length = math.hypot(3, 10)
    inward = (-10/length, -3/length)                                # from the edge between (10, 0) and (7, 10)
    for along in (.4, .5, .55):
        at = lambda depth: (10-3*along+inward[0]*depth, 10*along+inward[1]*depth, 0.)
        before = content(model)
        with pytest.raises(GeometryError, match="not strictly inside|does not fit inside"):
            punch_hole(model, face, at(.6-over), .6)
        assert content(model) == before
    punch_hole(model, face, at(.6005), .6)
    assert len(model.faces[face].holes) == 1


# --- which piece is which after an edit -------------------------------------------------------------------------------------------
def moved(points, dx):
    return tuple((x+dx, y) for x, y in points)


def strip(at):
    return tuple((x+at+y*.25, y) for x, y in ((0, -1), (2, -1), (2, 11), (0, 11)))


@pytest.mark.parametrize("make", [features, authored])
def test_a_piece_keeps_its_number_when_the_opening_passes_a_corner(make):
    """The strip leans over the lower left corner of the plate; the outline of the plate starts there."""
    made = make(strip(.1))
    model, sketch, cut = made[0], made[-2], made[-1]
    assert model.regenerate_features().success
    left, right = (area(model, now(model, cut, key)[0]) for key in ("face/0", "face/1"))
    for at in (-.1, -.4, .1, .6):
        assert redraw(model, sketch, strip(at)).success
        assert area(model, now(model, cut, "face/0")[0]) == pytest.approx(left, abs=8)
        assert area(model, now(model, cut, "face/1")[0]) == pytest.approx(right, abs=8)
    assert abs(left-right) > 40


def fingers(a, b):
    """An opening like a fork: it leaves the plate below its bridge as a piece between the two prongs."""
    return ((a, -1), (b, -1), (b, 9), (5, 9), (5, -1), (6, -1), (6, 11), (a, 11))


@pytest.mark.parametrize("make", [features, authored])
def test_the_number_of_a_piece_that_joins_another_is_not_given_away(make):
    made = make(fingers(2, 3))
    model, sketch, cut = made[0], made[-2], made[-1]
    assert model.regenerate_features().success
    at = {key: min(model.vertices[v].position[0] for use in model.faces[now(model, cut, key)[0]].loop
                   for v in (model.edges[use.edge].start, model.edges[use.edge].end))
          for key in model.features.get(cut.feature_id).outputs}
    assert sorted(at.values()) == pytest.approx([0, 3, 6])
    middle, right = (next(key for key, x in at.items() if x == pytest.approx(want)) for want in (3, 6))
    if make is authored:
        model.add_to_group("middle", [EntityRef("face", now(model, cut, middle)[0])])
    report = redraw(model, sketch, fingers(-3, -2))
    assert report.success, report.diagnostic
    outputs = model.features.get(cut.feature_id).outputs
    assert len(outputs) == 2 and middle not in outputs or area(model, now(model, cut, middle)[0]) > 30
    assert area(model, now(model, cut, right)[0]) == pytest.approx(40)
    if make is authored:
        ref, = model.group("middle")
        assert area(model, ref.id) == pytest.approx(100-10-cut_area(Polygon(fingers(-3, -2)))-30)


def test_openings_inside_the_pieces_do_not_tell_them_apart():
    """One cut with a strip that stays and two openings that change places: the pieces are told by the strip."""
    model, face = plate()
    model.features.capture_baseline(model)
    first = ((1, 2), (2, 2), (2, 3), (1, 3))
    sketches, profile = [], ()
    for points in (ACROSS, first, moved(first, 6)):
        d = SketchDefinition({str(i): p for i, p in enumerate(points)}, tuple("0123"))
        sketches.append(model.features.append("geometry.sketch.plane", parameters=d.to_parameters() | {
            "plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}}))
        profile += tuple(FeatureOutputRef(sketches[-1].feature_id, key, "edge") for key in sketch_wire_edge_keys(d)[0])
    cut = model.features.append("geometry.sketch.cut", parameters={"wire_sizes": [4, 4, 4]},
                                inputs={"target": (EntityRef("face", face),), "profile": profile})
    assert model.regenerate_features().success
    box_of = lambda key: model.sample_edge(model.faces[now(model, cut, key)[0]].loop[0].edge, [.5])[0][0] < 5
    before = [box_of("face/0"), box_of("face/1")]
    for sketch, points in ((sketches[1], moved(first, 6)), (sketches[2], first)):
        model.features.update(sketch.feature_id, parameters=dict(sketch.parameters) | {
            "points": {str(i): p for i, p in enumerate(points)}})
    assert model.regenerate_features().success
    assert [box_of("face/0"), box_of("face/1")] == before


def test_the_name_of_a_piece_that_is_gone_goes_nowhere():
    model, *_rest, sketch, cut = authored(moved(ACROSS, 3.9))
    keys = {key: FeatureOutputRef(cut.feature_id, key, "face") for key in ("face/0", "face/1", "face")}
    for name in ("face/0", "face/1"):
        model.add_to_group(name, model.features.resolve(keys[name], model))
    assert redraw(model, sketch, moved(ACROSS, 4.1)).success                 # the small piece on the right is cut away
    for state in (model, reload(model)):
        left, = state.features.resolve(keys["face"], state)
        assert state.features.resolve(keys["face/0"], state) == (left,) == state.group("face/0")
        assert state.features.resolve(keys["face/1"], state) == () == state.group("face/1")


def test_the_keys_of_pieces_that_were_joined_stand_for_what_holds_them():
    model, *_rest, sketch, cut = authored(ACROSS)
    keys = [FeatureOutputRef(cut.feature_id, key, "face") for key in ("face/0", "face/1", "face")]
    for points, count in ((EDGE, 1), (INSIDE, 1), (ACROSS, 2), (EDGE, 1)):
        model = reload(model)
        assert redraw(model, sketch, points).success
        made = {ref for ref in model.features.get(cut.feature_id).outputs.values()}
        assert len(made) == count
        assert [set(model.features.resolve(key, model)) for key in keys] == [made]*3


def test_the_whole_plate_leads_to_all_pieces_each_time_it_is_divided():
    """The legs of the opening end just inside the plate, and then over its edge: three pieces, one of them beside most lines."""
    def fork(y):
        return ((2, y), (3, y), (3, y+9), (6, y+9), (6, y), (7, y), (7, y+11), (2, y+11))
    model, *_rest, sketch, cut = authored(fork(-.1))
    whole = FeatureOutputRef(cut.feature_id, "face", "face")
    for step in range(2):
        assert redraw(model, sketch, fork(.1)).success
        model.add_to_group(f"whole {step}", model.features.resolve(whole, model))
        assert redraw(model, sketch, fork(-.1)).success
        pieces = set(model.features.get(cut.feature_id).outputs.values())
        assert "face" not in model.features.get(cut.feature_id).outputs and len(pieces) == 3
        assert set(model.features.resolve(whole, model)) == set(model.group(f"whole {step}")) == pieces


def test_an_opening_through_another_does_not_hide_which_piece_is_which():
    model, *_rest, sketch, cut = authored(ACROSS)
    second_cut(model, FeatureOutputRef(cut.feature_id, "face/0", "face"), ((3, -1), (5, -1), (5, 11), (3, 11)))
    report = redraw(model, sketch, moved(ACROSS, .3))
    assert report.success, report.diagnostic
    left, right = (area(model, now(model, cut, key)[0]) for key in ("face/0", "face/1"))
    assert (left, right) == (pytest.approx(30), pytest.approx(37))


ARMS = ((0, 0), (6, 0), (6, 8), (4, 8), (4, 2), (2, 2), (2, 4), (0, 4))


@pytest.mark.parametrize("corner", [((4, 2), (2, 2)), ((3, 2),)], ids=["flat bottom", "v bottom"])
def test_the_name_of_an_arm_does_not_go_to_another_arm_beside_the_same_line(corner):
    """The cut takes the tip of the left arm; made higher, it takes that arm wholly and the tip of the right arm is loose."""
    model, face = plate(ARMS[:4]+corner+ARMS[6:])
    model.features.capture_baseline(model)
    sketch, cut = second_cut(model, EntityRef("face", face), ((-1, 2.5), (3, 2.5), (3, 3), (-1, 3)))
    tip = FeatureOutputRef(cut.feature_id, "face/1", "face")
    named, = now(model, cut, "face/1")
    model.add_to_group("left tip", [EntityRef("face", named)])
    assert redraw(model, sketch, ((-1, 2.5), (7, 2.5), (7, 4.5), (-1, 4.5))).success
    for state in (model, reload(model)):
        assert state.features.resolve(tip, state) == () == state.group("left tip")
        assert len(state.features.get(cut.feature_id).outputs) == 2


def leg(left, y):
    """Right across from ``left`` to x = 6, with a leg to the right at height ``y``."""
    return ((left, -1), (6, -1), (6, y), (11, y), (11, y+1), (6, y+1), (6, 15), (left, 15))


@pytest.mark.parametrize("make", [features, authored])
def test_what_is_on_a_piece_goes_to_both_its_parts_and_not_to_the_piece_beside_it(make):
    """A leg of the opening comes in and divides the right piece, and its other side moves into the left one."""
    made = make(leg(4, 12))
    model, sketch, cut = made[0], made[-2], made[-1]
    assert model.regenerate_features().success
    keys = [FeatureOutputRef(cut.feature_id, key, "face") for key in ("face/0", "face/1")]
    if make is authored:
        for key, name in zip(keys, ("left", "right")):
            model.add_to_group(name, model.features.resolve(key, model))
    assert redraw(model, sketch, leg(3.5, 5)).success
    for state in (model, reload(model)):
        left, right = ([area(state, ref.id) for ref in state.features.resolve(key, state)] for key in keys)
        assert left == pytest.approx([35]) and sorted(right) == pytest.approx([16, 20])
        assert set(state.features.get(cut.feature_id).outputs) == {"face/0", "face/2", "face/3"}
        if make is authored:
            assert [set(state.group(name)) for name in ("left", "right")] == [set(state.features.resolve(key, state)) for key in keys]
    assert redraw(model, sketch, leg(4, 12)).success
    assert [area(model, model.features.resolve(key, model)[0].id) for key in keys] == pytest.approx([40, 40])


@pytest.mark.parametrize("make", [features, authored])
def test_pieces_that_each_hold_a_part_of_both_old_ones_are_joined_and_not_mixed_up(make):
    """The strip turns from upright to level: each new piece has a half of the left and a half of the right one."""
    model, *_rest, sketch, cut = make(ACROSS)
    assert model.regenerate_features().success
    keys = [FeatureOutputRef(cut.feature_id, key, "face") for key in ("face/0", "face/1")]
    level = ((-1, 5.7), (11, 3.3), (11, 4.3), (-1, 6.7))
    if make is authored:                                            # alike they are joined, unlike they are refused
        model.add_sheet([now(model, cut, "face/0")[0]], name="left")
        model.add_sheet([now(model, cut, "face/1")[0]], name="right")
        before = content(model)
        report = redraw(model, sketch, level)
        assert not report.success and "on different sheets" in str(report.diagnostic)
        assert all(content(model)[part] == before[part] for part in ("faces", "edges"))
        return
    assert redraw(model, sketch, level).success
    pieces = set(model.features.get(cut.feature_id).outputs.values())
    assert len(pieces) == 2
    for key in keys:
        assert set(model.features.resolve(key, model)) == pieces


@pytest.mark.parametrize("alike", [True, False])
def test_much_plate_that_goes_from_one_piece_to_the_other_joins_them(alike):
    """The opening is bent far to the right in its middle: 27.5 of the 40 m2 on the right are then in the left piece."""
    straight = ((4, -1), (6, -1), (6, 1), (6, 9), (6, 11), (4, 11), (4, 9), (4, 1))
    bent = ((4, -1), (6, -1), (9.5, 1), (9.5, 9), (6, 11), (4, 11), (9, 9), (9, 1))
    model, *_rest, sketch, cut = authored(straight)
    keys = [FeatureOutputRef(cut.feature_id, key, "face") for key in ("face/0", "face/1")]
    if not alike:
        for key, name in zip(keys, ("left", "right")):
            model.add_sheet([model.features.resolve(key, model)[0].id], name=name)
    report = redraw(model, sketch, bent)
    assert report.success == alike
    if alike:
        pieces = set(model.features.get(cut.feature_id).outputs.values())
        assert len(pieces) == 2 and all(set(model.features.resolve(key, model)) <= pieces for key in keys)
        assert set(model.features.resolve(keys[1], model)) == pieces
    else:
        assert "on different sheets" in str(report.diagnostic)


@pytest.mark.parametrize("alike", [True, False])
@pytest.mark.parametrize("one_outline", [True, False])
def test_plate_does_not_go_past_the_piece_between_two_openings_without_a_word(one_outline, alike):
    """Two openings, or the legs of one, move by 1.5 m: the left piece reaches plate of the right one, past the middle one."""
    def strip(x):
        return ((x, -1), (x+.25, -1), (x+.25, 11), (x, 11))

    def legs(x):
        return ((x, -1), (x+.25, -1), (x+.25, 9), (x+1, 9), (x+1, -1), (x+1.25, -1), (x+1.25, 11), (x, 11))

    def definition(points):
        return SketchDefinition({str(i): p for i, p in enumerate(points)}, tuple(map(str, range(len(points)))))

    def corners(model, face):
        return [tuple(model.vertex_position(model.oriented_start_vertex(use))[:2]) for use in model.faces[face].loop]
    model, *_rest, inside = authored(moved(INSIDE, 3))
    shapes = [(legs(2), legs(3.5))] if one_outline else [(strip(2), strip(3.5)), (strip(3), strip(4.5))]
    change, profile, sizes = [], [], []
    for points, later in shapes:
        sketch = model.features.append("geometry.sketch.plane", parameters=definition(points).to_parameters() | {
            "plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}})
        keys = sketch_wire_edge_keys(definition(points))[0]
        profile += [FeatureOutputRef(sketch.feature_id, key, "edge") for key in keys]
        sizes.append(len(keys))
        change.append((sketch, later))
    cut = model.features.append("geometry.sketch.cut", parameters={"wire_sizes": sizes}, inputs={
        "target": (FeatureOutputRef(inside.feature_id, "face", "face"),), "profile": tuple(profile)})
    assert model.regenerate_features().success
    outputs = model.features.get(cut.feature_id).outputs
    right, = (key for key, ref in outputs.items() if max(x for x, _y in corners(model, ref.id)) == 10)
    right, old = FeatureOutputRef(cut.feature_id, right, "face"), Polygon(corners(model, outputs[right].id))
    if not alike:
        model.set_face_metadata(model.features.resolve(right, model)[0].id, {"plate_code": "C"})
    for sketch, points in change:
        model.features.update(sketch.feature_id, parameters=dict(model.features.get(sketch.feature_id).parameters) | {
            "points": {str(i): p for i, p in enumerate(points)}})
    report = model.regenerate_features()
    assert report.success == alike
    if alike:
        holding = {ref for ref in model.features.get(cut.feature_id).outputs.values()
                   if Polygon(corners(model, ref.id)).intersection(old).area > 1e-6}
        assert len(holding) >= 2 and set(model.features.resolve(right, model)) == holding
    else:
        assert "with different metadata" in str(report.diagnostic)


def test_the_mark_of_a_cut_that_is_no_feature_stays_when_another_plate_is_edited():
    model, *_rest, sketch, _cut = authored(EDGE)
    other = model.add_plate(model.add_points([(20, 0, 0), (30, 0, 0), (30, 10, 0), (20, 10, 0)]))
    apply_sketch_cut(model, other, [draw(model, rectangle(24, -1, 26, 1))])
    marked, = (ref for ref, tags in model.tags.items() if LOOSE in tags and model.sample_edge(ref.id, [.5])[0][0] > 20)
    assert redraw(model, sketch, moved(EDGE, 1)).success
    assert LOOSE in reload(model).tags_for(marked)


@pytest.mark.parametrize("split", [False, True])
def test_an_opening_is_the_same_when_one_of_its_lines_becomes_two(split):
    """It moves by 0.5 m, and its left line is drawn in two parts now."""
    from anygeometry import SketchEntity, SketchWire

    def drawn(x, split=False):
        points = {"a": (x, -1), "b": (x+.25, -1), "c": (x+.25, 11), "d": (x, 11)}
        lines = [("bottom", "a", "b"), ("right", "b", "c"), ("top", "c", "d")]
        if split:
            points["e"] = (x, 5)
        lines += [("upper", "d", "e"), ("lower", "e", "a")] if split else [("left", "d", "a")]
        return SketchDefinition(points, version=2, entities=tuple(SketchEntity(name, "line", (a, b)) for name, a, b in lines),
                                wires=(SketchWire("slot", tuple(name for name, _a, _b in lines), True),))

    def inputs(sketch, d):
        keys = sketch_wire_edge_keys(d, ("slot",))[0]
        return {"wire_ids": ["slot"], "wire_sizes": [len(keys)]}, tuple(FeatureOutputRef(sketch.feature_id, key, "edge") for key in keys)
    model, *_rest, inside = authored(moved(INSIDE, 3))
    place = {"plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}}
    sketch = model.features.append("geometry.sketch.plane", parameters=drawn(2).to_parameters() | place)
    parameters, profile = inputs(sketch, drawn(2))
    cut = model.features.append("geometry.sketch.cut", parameters=parameters, inputs={
        "target": (FeatureOutputRef(inside.feature_id, "face", "face"),), "profile": profile})
    assert model.regenerate_features().success
    keys = sorted(model.features.get(cut.feature_id).outputs, key=lambda key: area(model, now(model, cut, key)[0]))
    for key in keys:
        model.set_face_metadata(now(model, cut, key)[0], {"plate_code": key})
    parameters, profile = inputs(sketch, drawn(2.5, split))
    record = model.features.get(cut.feature_id)
    model.features.update(sketch.feature_id, parameters=drawn(2.5, split).to_parameters() | place)
    model.features.update(cut.feature_id, parameters=dict(record.parameters) | parameters, inputs=dict(record.inputs) | {"profile": profile})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    assert [dict(model.faces[now(model, cut, key)[0]].metadata) for key in keys] == [{"plate_code": key} for key in keys]


def test_the_mark_of_a_cut_that_is_no_feature_stays_beside_a_plate_with_a_feature_cut():
    model = GeometryModel()
    v = model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (10, 0, -3), (0, 0, -3)])
    shared, *rest = [model.add_line(v[a], v[b]) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 0))]
    deck, web = model.add_face([shared, *rest[:3]]), model.add_face([shared, *rest[3:]])
    apply_sketch_cut(model, deck, [draw(model, rectangle(4, -1, 6, 1))])
    marked, = (ref for ref in model.resolve_ref(EntityRef("edge", shared)) if LOOSE in model.tags_for(ref))
    model.features.capture_baseline(model)
    d = SketchDefinition(dict(zip("0123", ((1, 1), (2, 1), (2, 2), (1, 2)))), tuple("0123"))
    source = model.features.append("geometry.sketch.plane", parameters=d.to_parameters() | {
        "plane": {"origin": [0, 0, 0], "normal": [0, 1, 0], "x_axis": [1, 0, 0]}})
    model.features.append("geometry.sketch.cut", parameters={"wire_sizes": [4]}, inputs={
        "target": (EntityRef("face", web),),
        "profile": tuple(FeatureOutputRef(source.feature_id, key, "edge") for key in sketch_wire_edge_keys(d)[0])})
    points = [model.features.append("geometry.point", parameters={"position": p}) for p in ((20, 0, 0), (30, 0, 0), (30, 10, 0), (20, 10, 0))]
    ends = [FeatureOutputRef(point.feature_id, "point", "vertex") for point in points]
    lines = [model.features.append("geometry.line", inputs={"start": (a,), "end": (b,)}) for a, b in zip(ends, ends[1:]+ends[:1])]
    third = model.features.append("geometry.face", inputs={"edges": tuple(FeatureOutputRef(line.feature_id, "edge", "edge") for line in lines)})
    sketch, _cut = second_cut(model, FeatureOutputRef(third.feature_id, "face", "face"), moved(EDGE, 20))
    assert LOOSE in model.tags_for(marked)
    for shape in (moved(EDGE, 21), moved(EDGE, 20)):
        assert redraw(model, sketch, shape).success
        assert LOOSE in reload(model).tags_for(marked)
        assert sum(LOOSE in tags for tags in model.tags.values()) == 2


def rectangle_points(a, b):
    return ((a, -1), (b, -1), (b, 1), (a, 1))


def named_boxes(boxes, tail=False):
    """A sketch with a named rectangle for each (name, x, x, y), all from y=-1, and an open line for another use."""
    from anygeometry import SketchEntity, SketchWire
    points, lines, wires = {}, [], []
    for name, a, b, top in boxes:
        ids = [name+str(i) for i in range(4)]
        points.update(zip(ids, ((a, -1), (b, -1), (b, top), (a, top))))
        sides = [SketchEntity(p+q, "line", (p, q)) for p, q in zip(ids, ids[1:]+ids[:1])]
        lines += sides
        wires.append(SketchWire(name, tuple(side.id for side in sides), True))
    if tail:
        points["tip"] = (boxes[-1][1], -2)
        lines.append(SketchEntity("tail", "line", (boxes[-1][0]+"0", "tip")))
        wires.append(SketchWire("tail", ("tail",), False))
    return SketchDefinition(points, version=2, entities=tuple(lines), wires=tuple(wires))


FLAT = {"plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}}


def named_inputs(sketch, drawing, names):
    groups = sketch_wire_edge_keys(drawing, names)
    return {"wire_ids": list(names), "wire_sizes": list(map(len, groups))}, tuple(
        FeatureOutputRef(sketch.feature_id, key, "edge") for group in groups for key in group)


def named_cut(model, target, drawing, names=()):
    sketch = model.features.append("geometry.sketch.plane", parameters=drawing.to_parameters() | FLAT)
    parameters, profile = named_inputs(sketch, drawing, names)
    cut = model.features.append("geometry.sketch.cut", parameters=parameters, inputs={
        "target": (FeatureOutputRef(target.feature_id, "face", "face"),), "profile": profile})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    return sketch, cut


def spans(model):
    """Where the marked edge parts are, along x."""
    return sorted(tuple(sorted(round(float(p[0]), 9) for p in model.sample_edge(ref.id, [0., 1.])))
                  for ref, tags in model.tags.items() if LOOSE in tags)


@pytest.mark.parametrize("tail", [False, True])
def test_the_mark_goes_along_when_the_sketch_has_a_line_for_another_use(tail):
    model, *_rest, inside = authored(moved(INSIDE, 3))
    sketch, _cut = named_cut(model, inside, named_boxes([("A", 2, 4, 1)], tail), ("A",))
    assert spans(model) == [(2, 4)]
    model.features.update(sketch.feature_id, parameters=named_boxes([("A", 6, 8, 1)], tail).to_parameters() | FLAT)
    assert model.regenerate_features().success
    assert spans(reload(model)) == [(6, 8)]


def test_an_outline_that_reaches_over_another_plate_does_not_take_the_mark_there():
    model, *_rest, inside = authored(INSIDE)
    other = model.add_plate(model.add_points([(20, 0, 0), (30, 0, 0), (30, 10, 0), (20, 10, 0)]))
    apply_sketch_cut(model, other, [draw(model, rectangle(24, -1, 26, 1))])
    sketch, _cut = named_cut(model, inside, named_boxes([("A", 6, 27, 1)]), ("A",))
    assert spans(model) == [(6, 10), (10, 10), (24, 26)]
    model.features.update(sketch.feature_id, parameters=named_boxes([("A", 2, 4, 1)]).to_parameters() | FLAT)
    assert model.regenerate_features().success
    assert spans(reload(model)) == [(2, 4), (24, 26)]


@pytest.mark.parametrize("names", [(), ("A", "B")])
def test_the_openings_of_a_cut_can_come_in_another_order(names):
    model, *_rest, inside = authored(moved(INSIDE, 3))
    fixed = ("B", 7, 7.25, 11)
    sketch, cut = named_cut(model, inside, named_boxes([("A", 2, 2.25, 11), fixed]), names)
    record = model.features.get(cut.feature_id)
    keys = sorted(record.outputs, key=lambda key: min(
        float(model.vertex_position(model.edges[use.edge].start)[0]) for use in model.faces[record.outputs[key].id].loop))
    assert len(keys) == 3
    for key in keys:
        model.set_face_metadata(record.outputs[key].id, {"plate_code": key})
    drawing = named_boxes([fixed, ("A", 2.5, 2.75, 11)])
    parameters, profile = named_inputs(sketch, drawing, names[::-1])
    model.features.update(sketch.feature_id, parameters=drawing.to_parameters() | FLAT)
    model.features.update(cut.feature_id, parameters=dict(record.parameters) | parameters, inputs=dict(record.inputs) | {"profile": profile})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    assert [dict(model.faces[now(model, cut, key)[0]].metadata) for key in keys] == [{"plate_code": key} for key in keys]


@pytest.mark.parametrize("names", [(), ("A",)])
def test_an_opening_keeps_its_name_when_all_its_lines_are_drawn_anew(names):
    from anygeometry import SketchEntity, SketchWire
    model, *_rest, inside = authored(moved(INSIDE, 3))
    sketch, cut = named_cut(model, inside, named_boxes([("A", 2, 2.25, 11)]), names)
    right = FeatureOutputRef(cut.feature_id, "face/1", "face")
    piece, = model.features.resolve(right, model)
    model.set_face_metadata(piece.id, {"plate_code": "right"})
    for step, x in enumerate((2.5, 3)):                             # what is known has to be there after an edit too
        model = reload(model)
        d = named_boxes([("A", x, x+.25, 11)])
        lines = tuple(SketchEntity(f"new {step} {line.id}", "line", line.points) for line in d.entities)
        d = SketchDefinition(d.points, version=2, entities=lines, wires=(SketchWire("A", tuple(line.id for line in lines), True),))
        parameters, profile = named_inputs(sketch, d, names)
        model.features.update(sketch.feature_id, parameters=d.to_parameters() | FLAT)
        model.features.update(cut.feature_id, parameters=parameters, inputs=dict(cut.inputs) | {"profile": profile})
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        piece, = model.features.resolve(right, model)
        assert dict(model.faces[piece.id].metadata) == {"plate_code": "right"}
        assert area(model, piece.id) == pytest.approx((SIDE-x-.25)*SIDE-inside_area(), abs=1e-9)


def inside_area():
    return Polygon(INSIDE).area


def test_the_plate_edge_has_no_old_division_left_when_the_plate_has_an_opening_inside_too():
    model, shared, *_rest, inside = authored(moved(INSIDE, 3))
    sketch, _cut = named_cut(model, inside, named_boxes([("A", 6, 8, 1)]), ("A",))
    for x in (7, 6.5, 1):
        model.features.update(sketch.feature_id, parameters=named_boxes([("A", x, x+2, 1)]).to_parameters() | FLAT)
        assert model.regenerate_features().success
        ends = [model.sample_edge(ref.id, [0., 1.])[:, 0].tolist() for ref in model.features.resolve(shared, model)]
        assert sorted(ends) == [[0, x], [x, x+2], [x+2, 10]] and spans(model) == [(x, x+2)]


def wall_edges(model, face, x):
    """The edges of a plate that lie on the line at ``x``."""
    return [use.edge for use in model.faces[face].loop if np.allclose(model.sample_edge(use.edge, [0., 1.])[:, 0], x)]


def beam_ends(model, beam):
    ends = [model.sample_edge(model.member_edge_uses[use].edge_id, [0., 1.])[:, :2].round(9).tolist()
            for use in model.members[beam].edge_use_ids]
    return sorted(end for pair in ends for end in pair)[::2*len(ends)-1]


def test_a_line_for_another_use_that_crosses_a_wall_does_not_take_what_is_on_it():
    from anygeometry import SketchEntity, SketchWire

    def drawing(x, depth=1):
        d = named_boxes([("A", 2, 4, depth)])
        return SketchDefinition(dict(d.points) | {"u": (x-.2, .4), "v": (x+.2, .6)}, version=2,
                                entities=(SketchEntity("tail", "line", ("u", "v")), *d.entities),
                                wires=(*d.wires, SketchWire("tail", ("tail",), False)))
    model, *_rest, inside = authored(moved(INSIDE, 3))
    sketch, cut = named_cut(model, inside, drawing(2), ("A",))
    beam = model.add_member(tuple(wall_edges(model, now(model, cut)[0], 2)), name="wall")
    for x, depth in ((4, 1), (2, 1), (4, 2)):
        model.features.update(sketch.feature_id, parameters=drawing(x, depth).to_parameters() | FLAT)
        assert model.regenerate_features().success
        assert beam_ends(reload(model), beam) == [[2, 0], [2, depth]]


def test_a_beam_on_a_part_of_a_wall_does_not_grow_without_a_word():
    model, *_rest, first = authored(rectangle_points(2, 4))
    small = ((1, .3), (3, .3), (3, .7), (1, .7))
    sketch, cut = second_cut(model, FeatureOutputRef(first.feature_id, "face", "face"), small)
    marked, = (ref for ref, tags in model.tags.items() if f"{LOOSE}:{cut.feature_id}" in tags)
    lone = reload(model)
    beam = lone.add_member((marked.id,), name="on the open part")
    lone.features.update(sketch.feature_id, parameters=dict(lone.features.get(sketch.feature_id).parameters) | {
        "points": {str(i): p for i, p in enumerate(((.4, .3), (1.6, .3), (1.6, .7), (.4, .7)))}})
    kept = content(lone)
    report = lone.regenerate_features()
    assert not report.success and "is on a part of a plate edge only" in str(report.diagnostic)
    assert content(lone) == kept and beam_ends(lone, beam) == [[2, .3], [2, .7]]
    lone.features.update(sketch.feature_id, parameters=model.features.get(sketch.feature_id).parameters)
    assert lone.regenerate_features().success and beam_ends(lone, beam) == [[2, .3], [2, .7]]
    # a beam along the whole wall goes along, whatever parts the wall has
    parts = sorted([marked.id, *wall_edges(model, now(model, cut)[0], 2)], key=lambda edge: -model.sample_edge(edge, [.5])[0][1])
    beam = model.add_member(tuple(parts), name="along the wall")
    for shape in (((.4, .3), (1.6, .3), (1.6, .7), (.4, .7)), small, ((1, .5), (3, .5), (3, .9), (1, .9))):
        assert redraw(model, sketch, shape).success
        assert beam_ends(reload(model), beam) == [[2, 0], [2, 1]]


def test_a_later_cut_that_names_the_plate_as_it_was_first_made():
    model, _shared, deck, _web, first_sketch, _first = authored(rectangle_points(2, 4))
    _sketch, cut = second_cut(model, FeatureOutputRef(deck.feature_id, "face", "face"), ((1, .3), (3, .3), (3, .7), (1, .7)))
    marked, = (ref for ref, tags in model.tags.items() if f"{LOOSE}:{cut.feature_id}" in tags)
    beam = model.add_member((marked.id,), name="on the open part")
    for depth in (2, 1.5):
        report = redraw(model, first_sketch, ((2, -1), (4, -1), (4, depth), (2, depth)))
        assert report.success, report.diagnostic
        assert beam_ends(reload(model), beam) == [[2, .3], [2, .7]]


def test_a_beam_on_a_part_of_the_edge_that_an_edit_leaves_as_it_is():
    model, shared, *_rest, first = authored(rectangle_points(2, 4))
    sketch, _cut = named_cut(model, first, named_boxes([("B", 6, 8, 1)]))
    part, = (ref.id for ref in model.features.resolve(shared, model) if model.sample_edge(ref.id, [.5])[0][0] == 1)
    beam = model.add_member((part,), name="beside it")
    for x in (7, 5):
        model.features.update(sketch.feature_id, parameters=named_boxes([("B", x, x+2, 1)]).to_parameters() | FLAT)
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        assert beam_ends(reload(model), beam) == [[0, 0], [2, 0]]


def test_a_sketch_that_cannot_be_read_is_told_in_the_report():
    from dataclasses import replace
    model, *_rest, inside = authored(moved(INSIDE, 3))
    drawing = named_boxes([("A", 2, 4, 11)])
    sketch, _cut = named_cut(model, inside, drawing, ("A",))
    one_end = replace(drawing, entities=(replace(drawing.entities[0], points=("A0",)), *drawing.entities[1:]))
    for parameters in ({"version": "bad"}, one_end.to_parameters()):
        model.features.update(sketch.feature_id, parameters=parameters | FLAT)
        before = content(model)
        report = model.regenerate_features()
        assert not report.success and f"feature {sketch.feature_id} failed" in str(report.diagnostic)
        assert content(model) == before
    model.features.update(sketch.feature_id, parameters=drawing.to_parameters() | FLAT)
    assert model.regenerate_features().success and len(model.faces) == 3


def box_cuts(boxes):
    """The plate with one cut after another, each with a rectangle ``(x, y, x, y)`` of its own."""
    model = GeometryModel()
    model.features.capture_baseline(model)
    corners = [FeatureOutputRef(model.features.append("geometry.point", parameters={"position": [x, y, 0]}).feature_id, "point", "vertex")
               for x, y in ((0, 0), (SIDE, 0), (SIDE, SIDE), (0, SIDE))]
    sides = tuple(FeatureOutputRef(model.features.append("geometry.line", inputs={"start": (a,), "end": (b,)}).feature_id, "edge", "edge")
                  for a, b in zip(corners, corners[1:]+corners[:1]))
    target = FeatureOutputRef(model.features.append("geometry.face", inputs={"edges": sides}).feature_id, "face", "face")
    sketches = []
    for x0, y0, x1, y1 in boxes:
        sketch, cut = second_cut(model, target, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        target = FeatureOutputRef(cut.feature_id, "face", "face")
        sketches.append(sketch)
    return model, sketches


def redraw_box(model, sketch, box):
    x0, y0, x1, y1 = box
    report = redraw(model, sketch, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    assert report.success, report.diagnostic


def edge_there(model, middle):
    """The edge of a plate, or part of one in an opening, with this middle."""
    of_plates = {use.edge for face in model.faces.values() for loop in (face.loop, *face.holes) for use in loop}
    edge, = (edge for edge in model.edges if np.allclose(model.sample_edge(edge, [.5])[0], (*middle, 0))
             and (edge in of_plates or LOOSE in model.tags_for(EntityRef("edge", edge))))
    return EntityRef("edge", edge)


def tagged(model, name):
    return sorted((ref for ref, tags in model.tags.items() if name in tags), key=lambda ref: ref.id)


@pytest.mark.parametrize("boxes,which,box,middles", [
    # the bottom of a wall with two later notches, when the upper one moves inside
    (((2, -1, 4, 4), (1, .4, 3, .8), (1, 2, 3, 2.4)), 2, (.4, 2, 1.6, 2.4), [(2, .2), (2, .6), (4, 2)]),
    # one notch moves past another one, there and back
    (((6, -1, 8, 1), (2, -1, 4, 1)), 1, (9, -1, 9.5, 1), [(7, 0), (6, .5), (8, .5)]),
    (((6, -1, 8, 1), (9, -1, 9.5, 1)), 1, (2, -1, 4, 1), [(7, 0), (6, .5), (8, .5)]),
    # another opening has divided the drawn line
    (((6.25, -1, 7.75, 3.5), (4.25, -1, 6.25, 2.5), (2.75, -1, 4.75, 3.75)), 0, (6.5, -1, 8, 3.5), [(5.5, 2.5), (4.5, 2.5)]),
    # a wall is the drawn line itself until a notch crosses it
    (((1.5, -1, 3.25, .5), (7.75, 2.5, 9.75, 3.75), (9, 2.25, 9.75, 2.75)), 0, (8.25, -1, 9, 4), [(9.375, 2.5), (9.75, 3.25)]),
])
def test_what_is_on_a_part_that_stays_is_on_that_part_only(boxes, which, box, middles):
    model, sketches = box_cuts(boxes)
    refs = {middle: edge_there(model, middle) for middle in middles}
    for middle, ref in refs.items():
        model.tag(ref, str(middle))
    redraw_box(model, sketches[which], box)
    model = reload(model)
    for middle, ref in refs.items():
        now_there = edge_there(model, middle)
        assert model.resolve_ref(ref) == (now_there,) and tagged(model, str(middle)) == [now_there]


def test_what_is_on_a_whole_wall_is_on_all_of_it_when_an_edit_moves_and_divides_it():
    model, sketches = box_cuts(((3, -1, 5, 3), (7, -1, 7.5, 4)))
    beam = model.add_member((edge_there(model, (4, 3)).id,), name="top")
    model.tag(edge_there(model, (4, 3)), "top")
    redraw_box(model, sketches[0], (4, -1, 9, 3))
    parts = tagged(reload(model), "top")
    assert sorted(ref.id for ref in parts) == sorted(model.member_edge_uses[use].edge_id for use in model.members[beam].edge_use_ids)
    assert sorted(model.sample_edge(ref.id, [.5])[0][0] for ref in parts) == [5.5, 7.25, 8.25]


def test_what_is_on_a_wall_does_not_go_to_the_loose_line_of_the_sketch():
    model, sketches = box_cuts(((1.5, -1, 3.25, .5), (7.75, 2.5, 9.75, 3.75), (9, 2.25, 9.75, 2.75)))
    model.tag(edge_there(model, (8.375, 2.5)), "wall")                                     # from 7.75 to 9
    refused_box(model, sketches[0], (8.25, -1, 9, 4), "it is not certain", "tag 'wall'")   # a part of it would be cut away
    model.tag(edge_there(model, (9.375, 2.5)), "wall")                                     # the rest of that side
    redraw_box(model, sketches[0], (8.25, -1, 9, 4))
    assert tagged(reload(model), "wall") == sorted(
        (edge_there(model, middle) for middle in ((8, 2.5), (9.375, 2.5))), key=lambda ref: ref.id)


@pytest.mark.parametrize("at, boxes, moves", [
    ((5.5, .25), ((5.75, -1, 7.25, 3), (4.75, -1, 5.5, .5)), [(0, (5.5, -1, 7, 3), 0)]),   # another opening gets the same line
    ((2, .5), ((2, -1, 4, 1), (6, -1, 7, 2)), [(0, (3, -1, 5, 1), 1), (0, (8, -1, 9.5, 1), 5), (0, (2, -1, 4, 1), -6)]),
    ((4, .5), ((2, -1, 4, 1), (6, -1, 7, 2)), [(0, (3, -1, 5, 1), 1), (0, (4, -1, 6, 1), 1), (1, (6, -1, 7, 4), 0)]),
])
def test_a_beam_keeps_its_direction(at, boxes, moves):
    from anygeometry.structural import Orientation
    model, sketches = box_cuts(boxes)
    beam = model.add_member((edge_there(model, at).id,), name="wall")

    def axis():
        use, = (model.member_edge_uses[use] for use in model.members[beam].edge_use_ids)
        return model.sample_edge(use.edge_id, [0., 1.] if use.orientation is Orientation.FORWARD else [1., 0.])
    before = axis()
    for which, box, dx in moves:
        redraw_box(model, sketches[which], box)
        before[:, 0] += dx
        assert axis().tolist() == before.tolist()


def test_a_beam_along_a_side_that_two_openings_share_keeps_its_shares_of_the_length():
    model, sketches = box_cuts(((5, 2.5, 8, 6.5), (2.5, 1.5, 6, 6.5)))                     # both end at y=6.5
    beam = model.add_member((edge_there(model, (5.5, 6.5)).id, edge_there(model, (3.75, 6.5)).id), name="top")
    redraw_box(model, sketches[1], (2.5, 1.5, 7, 6.5))
    uses = [model.member_edge_uses[use] for use in model.members[beam].edge_use_ids]
    assert [model.edge_length(use.edge_id) for use in uses] == pytest.approx([2, 2.5])
    assert [use.parent_range.length for use in uses] == pytest.approx([2/4.5, 2.5/4.5])


def test_a_point_where_an_opening_crosses_the_edge_goes_along_or_the_edit_is_refused():
    model, sketches = box_cuts(((2, -1, 4, 1),))
    crossing, = (ref for ref in (EntityRef("vertex", vertex) for vertex in model.vertices)
                 if np.allclose(model.vertex_position(ref.id), (4, 0, 0)) and len(model.edges_using_vertex(ref.id)) > 1)
    model.tag(crossing, "corner")
    redraw_box(model, sketches[0], (5, -1, 7, 1))
    ref, = tagged(model, "corner")
    assert model.vertex_position(ref.id).tolist() == [7, 0, 0]
    refused_box(model, sketches[0], (5, 2, 7, 3), "it is not certain", "tag 'corner'", f"point {ref.id}")


def point_there(model, at):
    """The point at a place that an edge of a plate, or a part of it in an opening, ends at."""
    used = {vertex for edge in model.edges.values() for vertex in (edge.start, edge.end)
            if model.faces_using_edge(edge.id) or LOOSE in model.tags.get(EntityRef("edge", edge.id), ())}
    ref, = (EntityRef("vertex", vertex) for vertex in used if np.allclose(model.vertex_position(vertex), (*at, 0)))
    return ref


@pytest.mark.parametrize("what", ["tag", "group"])
@pytest.mark.parametrize("at, boxes", [
    ((4, 4), {0: (.5, -1, 1.5, 4), 1: (6, -1, 7, 4)}),              # the corner of both, in the sketch of each
    ((4, 3), {1: (6, -1, 7, 4)}),                                   # the corner of the second notch on the wall of the first one, which stays
    ((4, 0), {0: (.5, -1, 1.5, 4), 1: (6, -1, 7, 4)}),              # where both cross the edge: only open air is beside it
    ((4, 0), {1: (6, -1, 7, 4)}),
])
def test_a_point_that_two_openings_share_does_not_go_with_one_of_them(at, boxes, what):
    model, sketches = box_cuts(((2, -1, 4, 4), (4, -1, 5, at[1] or 3)))
    ref = point_there(model, at)
    attach(model, what, ref)
    for i, (x0, y0, x1, y1) in boxes.items():
        parameters = dict(model.features.get(sketches[i].feature_id).parameters)
        model.features.update(sketches[i].feature_id, parameters=parameters | {
            "points": {str(j): p for j, p in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))}})
    before = content(model)
    report = model.regenerate_features()
    if report.success:                                              # it is where it was, or the edit is refused
        ref, = tagged(model, "it") if what == "tag" else model.groups["it"]
        assert model.vertex_position(ref.id).tolist() == [*at, 0]
    else:
        assert "it is not certain what" in report.diagnostic and "'it'" in report.diagnostic
        assert content(model) == before


@pytest.mark.parametrize("what", ["tag", "group", "beam", "point"])
@pytest.mark.parametrize("saved", [False, True])
def test_a_cut_that_gets_another_outline_of_its_sketch_does_not_leave_things_on_the_old_one(what, saved):
    model, *_, base = authored(((8, -1), (9, -1), (9, 1), (8, 1)))
    drawing = named_boxes([("A", 2, 4, 3), ("B", 5, 7, 2)])
    sketch, cut = named_cut(model, base, drawing, ("A",))
    attach(model, "tag" if what == "point" else what, point_there(model, (4, 3)) if what == "point" else edge_there(model, (3, 3)))
    parameters, profile = named_inputs(sketch, drawing, ("B",))
    model.features.update(cut.feature_id, parameters=parameters, inputs=dict(model.features.get(cut.feature_id).inputs) | {"profile": profile})
    model.features.update(cut.feature_id, name="B")                 # a second change before the replay
    if saved:
        model = reload(model)
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "it is not certain what" in report.diagnostic, report.diagnostic
    assert content(model) == before


def test_a_cut_that_gets_another_outline_is_saved_as_if_it_was_made_with_it():
    models = []
    for names in (("A",), ("B",)):
        model, *_, base = authored(((8, -1), (9, -1), (9, 1), (8, 1)))
        drawing = named_boxes([("A", 2, 4, 3), ("B", 5, 7, 2)])
        sketch, cut = named_cut(model, base, drawing, names)
        parameters, profile = named_inputs(sketch, drawing, ("B",))
        model.features.update(cut.feature_id, parameters=parameters, inputs=dict(model.features.get(cut.feature_id).inputs) | {"profile": profile})
        assert model.regenerate_features().success
        models.append(model)
    first, second = ({key: value for key, value in model.features.get(cut.feature_id).parameters.items() if key != "shape"} for model in models)
    assert first == second                                          # the checksum of the shape has the numbers of the edges in it


@pytest.mark.parametrize("what", ["tag", "group", "beam"])
@pytest.mark.parametrize("feature", [True, False])
@pytest.mark.parametrize("later", [((3, -1), (5, -1), (5, 1), (3, 1)), ((2, 2), (4, 2), (4, 3), (2, 3))])
def test_an_edit_that_makes_the_plate_again_does_not_lose_what_was_given_later(what, feature, later):
    model = GeometryModel()
    corners = [EntityRef("vertex", model.add_point(x, y, 0)) for x, y in ((0, 0), (10, 0), (10, 10), (0, 10))]
    plain = None if feature else EntityRef("face", model.add_plate([ref.id for ref in corners]))
    model.features.capture_baseline(model)
    target = plain or FeatureOutputRef(
        model.features.append("geometry.plate", inputs={"vertices": tuple(corners)}).feature_id, "face", "face")
    sketch, _cut = second_cut(model, target, ((2, -1), (4, -1), (4, 1), (2, 1)))
    attach(model, what, edge_there(model, (1, 0)))
    parameters = model.features.get(sketch.feature_id).parameters
    model.features.update(sketch.feature_id, parameters=dict(parameters) | {"points": {str(i): p for i, p in enumerate(later)}})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "first state" in report.diagnostic and "it" in report.diagnostic, report.diagnostic
    assert content(model) == before


def curved_notch(y, end):
    """A notch from x=2 to 6.4 whose top is one arc from (2, 3) through (4, y)."""
    from anygeometry import SketchEntity, SketchWire
    edges = (SketchEntity("arc", "arc", tuple("AMB")), *(SketchEntity(a+b, "line", (a, b)) for a, b in zip("BCD", "CDA")))
    return SketchDefinition(dict(A=(2, 3), M=(4, y), B=(6.4, end), C=(6.4, -1), D=(2, -1)), version=2, entities=edges,
                            wires=(SketchWire("curve", tuple(edge.id for edge in edges), True),))


@pytest.mark.parametrize("what", ["tag", "group", "beam"])
def test_an_arc_that_is_bent_the_other_way_is_not_in_the_same_place(what):
    def boxes(a, b):
        return tuple({str(i): p for i, p in enumerate(((x, -1), (x+1, -1), (x+1, 5), (x, 5)))} for x in (a, b))
    model, *_, base = authored(((8, -1), (9, -1), (9, 1), (8, 1)))
    sketch, cut = named_cut(model, base, curved_notch(4, 2.2), ("curve",))
    others = []
    for points in boxes(6, .5):                                     # the first of them divides the arc, at (6, 3)
        other, cut = second_cut(model, FeatureOutputRef(cut.feature_id, "face", "face"), tuple(points.values()))
        others.append(other)
    attach(model, what, edge_there(model, (4, 4)))
    model.features.update(sketch.feature_id, parameters=curved_notch(2, 3.8).to_parameters() | FLAT)
    for other, points in zip(others, boxes(.5, 6)):                 # and now the second one, at the same point
        model.features.update(other.feature_id, parameters=dict(model.features.get(other.feature_id).parameters) | {"points": points})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "it is not certain what" in report.diagnostic, report.diagnostic
    assert content(model) == before


@pytest.mark.parametrize("what", ["tag", "group", "beam"])
@pytest.mark.parametrize("divided", [True, False])
def test_what_is_in_an_opening_does_not_go_to_the_openings_that_come_there_instead(what, divided):
    model, sketches = box_cuts(((2, -1, 6, 2), (.5, -1, 1.5, 3), (8, -1, 9, 2)))
    attach(model, what, edge_there(model, (4, 0)))                  # in the first opening
    for sketch, (a, b, top) in zip(sketches, ((8, 9, 2), (3, 4, 3) if divided else (.5, 1.5, 3), (2, 6, 2))):
        model.features.update(sketch.feature_id, parameters=dict(model.features.get(sketch.feature_id).parameters) | {
            "points": {str(i): p for i, p in enumerate(((a, -1), (b, -1), (b, top), (a, top)))}})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "it is not certain what" in report.diagnostic, report.diagnostic
    assert content(model) == before


@pytest.mark.parametrize("what", ["tie", "point", "line", "plate", "sheet", "metadata", "datum", "moved corner", "hole", "hole beside",
                                  "turned beam", "turned beam on the cut edge", "part"])
@pytest.mark.parametrize("feature", [True, False])
def test_an_edit_that_makes_the_plate_again_does_not_lose_what_was_added_later(what, feature):
    from anygeometry.operations import punch_hole
    from anygeometry.structural import AttachmentEvidence, AttachmentKind, ParameterRange
    model = GeometryModel()
    corners = [EntityRef("vertex", model.add_point(x, y, 0)) for x, y in ((0, 0), (10, 0), (10, 10), (0, 10))]
    plain = None if feature else EntityRef("face", model.add_plate([ref.id for ref in corners]))
    beside = model.add_plate([model.add_point(x, y, 0) for x, y in ((20, 0), (30, 0), (30, 10), (20, 10))])
    part = model.add_part(name="datums")
    if feature:
        model.add_line(corners[0].id, corners[1].id)                # the plate of the feature gets this edge
    line, = (EntityRef("edge", edge) for edge in model.edges
             if np.allclose(model.sample_edge(edge, [.5])[0], (5 if what == "turned beam on the cut edge" else 25, 0, 0)))
    beam = model.add_member((line.id,), name="beam")
    model.features.capture_baseline(model)
    target = plain or FeatureOutputRef(
        model.features.append("geometry.plate", inputs={"vertices": tuple(corners)}).feature_id, "face", "face")
    sketch, cut = second_cut(model, target, ((2, -1), (4, -1), (4, 1), (2, 1)))
    face, = model.resolve_ref(model.features.get(cut.feature_id).outputs["face"])
    if what == "tie":
        vertex = model.add_point(1, 0, 0)
        model.add_attachment(None, AttachmentKind.VERTEX_ON_EDGE, "edge", edge_there(model, (1, 0)).id, ParameterRange.point(0),
                             (ParameterRange.point(.5),), source_kind="vertex", source_id=vertex, evidence=AttachmentEvidence.EXACT)
    elif what == "point":
        model.add_point(20, 0, 0)
    elif what == "line":
        model.add_line(model.add_point(20, 0, 0), model.add_point(20, 5, 0))
    elif what == "plate":
        model.add_plate([model.add_point(x, y, 0) for x, y in ((40, 0), (50, 0), (50, 10), (40, 10))])
    elif what == "datum":
        model.mark_construction_vertices((model.add_point(20, 0, 5),), part_id=part)
    elif what == "part":
        model.add_part(name="later")
    elif what.startswith("turned beam"):
        model.reverse_member(beam)
    elif what == "moved corner":
        model.move_point(corners[2].id, 10, 12, 0)
    elif what.startswith("hole"):
        punch_hole(model, beside if what == "hole beside" else face.id, (25 if what == "hole beside" else 7, 7, 0), 1.)
    elif what == "sheet":
        model.add_sheet((face.id,), name="deck")
    else:
        model.set_face_metadata(face.id, {"panel": "west"})
    parameters = model.features.get(sketch.feature_id).parameters
    model.features.update(sketch.feature_id, parameters=dict(parameters) | {
        "points": {str(i): p for i, p in enumerate(((2, -1), (4, -1), (4, 2), (2, 2)))}})
    before = content(model)
    report = model.regenerate_features()
    direct = what in ("hole", "moved corner")                       # of the plate that is cut
    assert not report.success and ("changed without a feature" if direct else "first state") in report.diagnostic, report.diagnostic
    assert content(model) == before


@pytest.mark.parametrize("first", [True, False], ids=["full replay", "from the cut on"])
@pytest.mark.parametrize("given", [True, False])
def test_a_cut_over_an_edge_cannot_be_moved_to_another_plate(first, given):
    model = GeometryModel()
    corners = [tuple(EntityRef("vertex", model.add_point(x+a, b, 0)) for a, b in ((0, 0), (10, 0), (10, 10), (0, 10))) for x in (0, 12)]
    model.features.capture_baseline(model)
    if not first:
        model.features.append("geometry.point", parameters={"position": [0, 0, 9]})
    west, east = (FeatureOutputRef(model.features.append("geometry.plate", inputs={"vertices": points}).feature_id, "face", "face")
                  for points in corners)
    sketch, cut = second_cut(model, west, ((2, -1), (4, -1), (4, 3), (2, 3)))
    if given:
        face, = model.features.resolve(west, model)
        model.tag(face, "west panel")
    model.features.update(cut.feature_id, inputs=dict(model.features.get(cut.feature_id).inputs) | {"target": (east,)})
    parameters = model.features.get(sketch.feature_id).parameters
    model.features.update(sketch.feature_id, parameters=dict(parameters) | {
        "points": {str(i): p for i, p in enumerate(((14, -1), (16, -1), (16, 3), (14, 3)))}})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "another plate" in report.diagnostic, report.diagnostic
    assert content(model) == before
    model.features.update(cut.feature_id, inputs=dict(model.features.get(cut.feature_id).inputs) | {"target": (west,)})
    model.features.update(sketch.feature_id, parameters=parameters)
    if given:                                                       # a full replay would lose the tag
        model.untag(face, "west panel")
    assert model.regenerate_features().success
    assert "made_of" not in model.features.get(cut.feature_id).parameters


CHANGES = ["hole", "hole of lines", "moved corner", "moved corner of the opening", "divided edge"]


def change_directly(model, face, what):
    from anygeometry.operations import punch_hole, trim_face
    def corner(*at):
        return next(vertex for vertex in model.vertices if np.allclose(model.vertex_position(vertex), (*at, 0)))
    if what == "hole":
        punch_hole(model, face, (5, 5, 0), 1.)
    elif what == "hole of lines":
        trim_face(model, face, (tuple(OrientedEdge(edge, True) for a, b in zip(HOLE, HOLE[1:]+HOLE[:1]) for edge in model.edges
                                      if (model.edges[edge].start, model.edges[edge].end) == (corner(*a), corner(*b))),))
    elif what == "divided edge":
        model.split_edge(edge_there(model, (5, 10)).id, .5)
    else:
        vertex, to = (corner(10, 10), (10, 12)) if what == "moved corner" else (corner(4, 1), (4, 1.5))
        model.move_point(vertex, *to, 0)


HOLE = ((5, 6), (7, 6), (7, 8), (5, 8))


@pytest.mark.parametrize("appended", [False, True])
@pytest.mark.parametrize("edited", [0, 1])
@pytest.mark.parametrize("what", CHANGES)
@pytest.mark.parametrize("make", ["plain", "from the cut on"])
def test_an_edit_does_not_undo_a_change_that_no_feature_has_made(make, what, edited, appended):
    if make == "plain":
        model, face = plate()
        ring = [model.add_point(x, y, 0) for x, y in HOLE]
        for a, b in zip(ring, ring[1:]+ring[:1]):
            model.add_line(a, b)
        model.features.capture_baseline(model)
        target = EntityRef("face", face)
    else:
        model, *_, base = authored(((8.5, 3), (9, 3), (9, 4), (8.5, 4)))
        ring = [model.add_point(x, y, 0) for x, y in HOLE]
        for a, b in zip(ring, ring[1:]+ring[:1]):
            model.add_line(a, b)
        target = FeatureOutputRef(base.feature_id, "face", "face")
    sketches = []
    for a in (2, 6):
        sketch, cut = second_cut(model, target, ((a, -1), (a+2, -1), (a+2, 1), (a, 1)))
        target = FeatureOutputRef(cut.feature_id, "face", "face")
        sketches.append(sketch)
    face, = model.features.resolve(target, model)
    change_directly(model, face.id, what)
    if appended:                                                    # a new feature does not make the change a part of the history
        model.features.append("geometry.point", parameters={"position": [40, 0, 0]})
        assert model.regenerate_features().success
        second_cut(model, target, ((8.5, -1), (9, -1), (9, 1), (8.5, 1)))
    model = reload(model)
    a = (2, 6)[edited]
    model.features.update(sketches[edited].feature_id, parameters=dict(model.features.get(sketches[edited].feature_id).parameters) | {
        "points": {str(i): p for i, p in enumerate(((a, -1), (a+2, -1), (a+2, 2), (a, 2)))}})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "changed without a feature" in report.diagnostic, report.diagnostic
    assert content(model) == before


def deck_and_web(first="deck", notch=((2, -1), (4, -1), (4, 1), (2, 1))):
    """A plate with a notch and an upright plate on the notched edge, all by features; ``first`` is the one that is made first."""
    model = GeometryModel()
    model.features.capture_baseline(model)
    at = [FeatureOutputRef(model.features.append("geometry.point", parameters={"position": list(p)}).feature_id, "point", "vertex")
          for p in ((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (10, 0, -3), (0, 0, -3))]
    line = [FeatureOutputRef(model.features.append("geometry.line", inputs={"start": (at[a],), "end": (at[b],)}).feature_id, "edge", "edge")
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 0))]
    edges = {"deck": tuple(line[:4]), "web": (line[0], *line[4:])}
    made = {name: model.features.append("geometry.face", inputs={"edges": edges[name]}) for name in sorted(edges, key=lambda name: name != first)}
    if notch is None:
        assert model.regenerate_features().success
        return model, at, line, made["web"], None
    sketch, _cut = second_cut(model, FeatureOutputRef(made["deck"].feature_id, "face", "face"), notch)
    return model, at, line, made["web"], sketch


DEEPER = ((2, -1), (4, -1), (4, 2), (2, 2))


def far_plate(model, *at):
    points = tuple(FeatureOutputRef(model.features.append("geometry.point", parameters={"position": [x, y, 0]}).feature_id, "point", "vertex")
                   for x, y in at or ((30, 0), (40, 0), (40, 10), (30, 10)))
    plate = model.features.append("geometry.plate", inputs={"vertices": points})
    assert model.regenerate_features().success
    return plate, points


def refused(model, sketch, points, *why):
    model = reload(model)
    parameters = model.features.get(sketch.feature_id).parameters
    model.features.update(sketch.feature_id, parameters=dict(parameters) | {"points": {str(i): p for i, p in enumerate(points)}})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and any(text in report.diagnostic for text in why), report.diagnostic
    assert content(model) == before


@pytest.mark.parametrize("cut_inside", [False, True])
@pytest.mark.parametrize("what", ["hole", "two plates", "divided edge"])
def test_an_edit_does_not_undo_what_was_done_to_a_plate_far_away(what, cut_inside):
    from anygeometry.operations import punch_hole, split_face_at
    model, (sketch,) = box_cuts(((2, -1, 4, 1),))
    plate, _points = far_plate(model)
    if cut_inside:
        _, plate = second_cut(model, FeatureOutputRef(plate.feature_id, "face", "face"), ((32, 2), (33, 2), (33, 3), (32, 3)))
    face, = now(model, plate)
    if what == "hole":
        punch_hole(model, face, (37, 5, 0), 1.)
    elif what == "two plates":
        split_face_at(model, face, 1, .7)
    else:
        model.split_edge(edge_there(model, (35, 10)).id, .5)
    refused(model, sketch, DEEPER, "without a feature")


@pytest.mark.parametrize("edit", [DEEPER, tuple((x+4, y) for x, y in DEEPER)])
@pytest.mark.parametrize("first", ["deck", "web"])
@pytest.mark.parametrize("what", ["hole", "corner", "divided edge", "division of the shared edge"])
def test_an_edit_does_not_undo_what_was_done_to_the_plate_beside_the_cut(what, first, edit):
    from anygeometry.operations import punch_hole
    model, at, line, web, sketch = deck_and_web(first)
    face, = now(model, web)
    if what == "hole":
        punch_hole(model, face, (5, 0, -1.5), .5)
    elif what == "corner":
        point, = model.features.resolve(at[4], model)
        model.move_point(point.id, 10, 0, -4)
        model = reload(model)                                       # that point is not made again: the plate keeps it
        assert redraw(model, sketch, edit).success
        assert np.allclose(model.vertex_position(model.features.resolve(at[4], model)[0].id), (10, 0, -4))
        assert {tuple(model.vertex_position(v)) for v in (point.id,)} <= {
            tuple(model.vertex_position(model.edges[use.edge].start)) for use in model.faces[now(model, web)[0]].loop} | {
            tuple(model.vertex_position(model.edges[use.edge].end)) for use in model.faces[now(model, web)[0]].loop}
        return
    elif what == "divided edge":
        edge, = model.features.resolve(line[5], model)
        model.split_edge(edge.id, .5)
    else:
        model.split_edge(edge_there(model, (7, 0)).id, .5)
    refused(model, sketch, edit, "without a feature")


@pytest.mark.parametrize("first", ["deck", "web"])
def test_the_plate_beside_the_cut_keeps_its_properties(first):
    model, _at, _line, web, sketch = deck_and_web(first)
    face, = now(model, web)
    model.set_face_metadata(face, {"thickness": 12})
    model.tag(EntityRef("face", face), "web")
    model.add_sheet((face,), name="W")
    model = reload(model)
    assert redraw(model, sketch, DEEPER).success
    face, = now(model, web)
    assert dict(model.faces[face].metadata) == {"thickness": 12} and tagged(model, "web") == [EntityRef("face", face)]
    sheet, = model.sheets.values()
    assert [model.face_uses[use].face_id for use in sheet.face_use_ids] == [face]


@pytest.mark.parametrize("kind", ["copy", "mirror"])
@pytest.mark.parametrize("first", ["deck", "web"])
def test_a_copy_of_the_plate_beside_the_cut_keeps_what_it_was_given_or_the_edit_is_refused(first, kind):
    model, _at, _line, web, sketch = deck_and_web(first)
    parameters = {"matrix": [[1, 0, 0, 0], [0, 1, 0, -5], [0, 0, 1, 0], [0, 0, 0, 1]]} if kind == "copy" else {
        "plane_point": [0, -5, 0], "plane_normal": [0, 1, 0]}
    copy = model.features.append(f"geometry.{kind}", inputs={"entities": (FeatureOutputRef(web.feature_id, "face", "face"),)}, parameters=parameters)
    assert model.regenerate_features().success

    def copied():
        refs = [ref for ref in model.features.get(copy.feature_id).outputs.values() if ref.kind == "face"]
        return [face for ref in refs for face in model.resolve_ref(ref)]
    face, = copied()
    model.tag(face, "it")
    model.set_face_metadata(face.id, {"thickness": 7})
    model.add_sheet((face.id,), name="S")
    model = reload(model)
    assert redraw(model, sketch, DEEPER).success
    assert tagged(model, "it") == copied() and dict(model.faces[copied()[0].id].metadata) == {"thickness": 7}
    sheet, = model.sheets.values()
    assert [model.face_uses[use].face_id for use in sheet.face_use_ids] == [copied()[0].id]
    edge = next(EntityRef("edge", use.edge) for use in model.faces[copied()[0].id].loop
                if model.vertex_position(model.edges[use.edge].start)[2] == model.vertex_position(model.edges[use.edge].end)[2] == 0)
    model.tag(edge, "one part")                                     # of the copy of the divided edge
    refused(model, sketch, ((2, 1), (4, 1), (4, 2), (2, 2)), "it is not certain what")


def plates_with_a_copy(make, kind, of="deck", when="after", notch=((2, -1), (4, -1), (4, 1), (2, 1))):
    """A deck with a notch and a web on the notched edge, and a copy of one of them far away, made before or after the notch."""
    model = GeometryModel()
    if make == "plain":
        v = model.add_points(((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (10, 0, -3), (0, 0, -3)))
        plates = {"deck": EntityRef("face", model.add_plate(v[:4])), "web": EntityRef("face", model.add_plate([v[1], v[0], v[5], v[4]]))}
        model.features.capture_baseline(model)
    else:
        model, _at, line, web, _ = deck_and_web("deck", None)
        deck = next(record for record in model.features.records if record.kind == "geometry.face" and record.feature_id != web.feature_id)
        plates = {"deck": FeatureOutputRef(deck.feature_id, "face", "face"), "web": FeatureOutputRef(web.feature_id, "face", "face")}
    parameters = {"copy": {"matrix": [[1, 0, 0, 0], [0, 1, 0, 50], [0, 0, 1, 40], [0, 0, 0, 1]]},
                  "mirror": {"plane_point": [0, 0, 20], "plane_normal": [0, 0, 1]},
                  "pattern.linear": {"direction": [0, 0, 1], "spacing": 40., "count": 1}}[kind]

    def copied():
        return model.features.append(f"geometry.{kind}", inputs={"entities": (plates[of],)}, parameters=parameters)
    if when == "before":
        copy = copied()
        assert model.regenerate_features().success
    sketch, cut = second_cut(model, plates["deck"], notch)
    if when == "after":
        if of == "deck" and make != "plain":
            plates["deck"] = FeatureOutputRef(cut.feature_id, "face", "face")
        copy = copied()
        assert model.regenerate_features().success
    return model, sketch, copy


def copied_faces(model, copy):
    """The plates of a copy, without the source that a pattern has as its first one."""
    refs = [ref for ref in model.features.get(copy.feature_id).outputs.values() if ref.kind == "face"]
    return sorted({ref.id for made in refs for ref in model.resolve_ref(made) if abs(outline_middle(model, ref.id)[2]) > 5})


def outline_middle(model, face):
    return np.mean([model.vertex_position(model.edges[use.edge].start) for use in model.faces[face].loop], axis=0)


def areas_of(model):
    from anygeometry.face_measures import face_area_centroid
    return sorted(round(float(face_area_centroid(model, face)[0]), 9) for face in model.faces)


KINDS = ["copy", "mirror", "pattern.linear"]
SOMEWHERE = {"deeper": DEEPER, "along": ((5, -1), (7, -1), (7, 1), (5, 1)), "far edge": ((2, 8), (4, 8), (4, 11), (2, 11)),
             "corner": ((8, -1), (11, -1), (11, 2), (8, 2)), "inside": ((4, 4), (6, 4), (6, 6), (4, 6))}


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("of", ["deck", "web"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("make", ["plain", "features"])
def test_a_notch_can_be_edited_when_a_plate_has_a_copy(make, kind, of, when):
    for name, points in SOMEWHERE.items():
        model, sketch, copy = plates_with_a_copy(make, kind, of, when)
        face, = copied_faces(model, copy)
        if make != "plain":
            model.tag(EntityRef("face", face), "it")
        model = reload(model)
        report = redraw(model, sketch, points)
        assert report.success, (name, report.diagnostic)
        new, _sketch, new_copy = plates_with_a_copy(make, kind, of, when, points)
        assert areas_of(model) == areas_of(new), name
        if make != "plain":
            assert [ref.id for ref in tagged(model, "it")] == copied_faces(model, copy)


@pytest.mark.parametrize("what", ["wall", "hole", "copy"])
@pytest.mark.parametrize("make", ["plain", "features"])
def test_what_a_later_feature_has_made_of_a_copy_is_still_there(make, what):
    def built(points):
        model, sketch, copy = plates_with_a_copy(make, "copy", notch=points)
        outputs = model.features.get(copy.feature_id).outputs
        face, = (FeatureOutputRef(copy.feature_id, key, "face") for key, ref in outputs.items() if ref.kind == "face")
        edge, = (FeatureOutputRef(copy.feature_id, key, "edge") for key, ref in outputs.items()
                 if ref.kind == "edge" and np.allclose(model.sample_edge(ref.id, [.5])[0], (5, 60, 40)))
        if what == "wall":
            model.features.append("geometry.extrude", inputs={"edges": (edge,)}, parameters={"vector": [0, 0, 2]})
        elif what == "hole":
            model.features.append("geometry.trim_hole", inputs={"face": (face,)}, parameters={"centre": [8, 57, 40], "radius": .5})
        else:
            model.features.append("geometry.copy", inputs={"entities": (face,)}, parameters={
                "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 30], [0, 0, 0, 1]]})
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        return model, sketch
    model, sketch = built(((2, -1), (4, -1), (4, 1), (2, 1)))
    if what == "hole" and make == "plain":
        return                                                      # an older limit: no checkpoint
    count = len(model.faces)
    model = reload(model)
    report = redraw(model, sketch, DEEPER)
    assert report.success, report.diagnostic
    assert len(model.faces) == count and all(record.state == "ok" for record in model.features.records)
    assert areas_of(model) == areas_of(built(DEEPER)[0])


def test_a_later_feature_that_loses_what_it_is_made_from_refuses_the_edit():
    model, sketch, copy = plates_with_a_copy("features", "copy")
    outputs = model.features.get(copy.feature_id).outputs
    edge, = (FeatureOutputRef(copy.feature_id, key, "edge") for key, ref in outputs.items()
             if ref.kind == "edge" and np.allclose(model.sample_edge(ref.id, [.5])[0], (3, 51, 40)))     # the top of the notch
    model.features.append("geometry.extrude", inputs={"edges": (edge,)}, parameters={"vector": [0, 0, 2]})
    assert model.regenerate_features().success
    refused(model, sketch, DEEPER, "is made from")


@pytest.mark.parametrize("what", ["hole", "corner", "turned", "divided edge"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("of", ["deck", "web"])
@pytest.mark.parametrize("make", ["plain", "features"])
def test_an_edit_does_not_undo_what_was_done_to_a_copy(make, of, kind, what):
    from anygeometry.editing import reverse_face
    from anygeometry.operations import punch_hole
    model, sketch, copy = plates_with_a_copy(make, kind, of)
    face, = copied_faces(model, copy)
    edges = [use.edge for use in model.faces[face].loop]
    points = {vertex: model.vertex_position(vertex) for edge in edges for vertex in (model.edges[edge].start, model.edges[edge].end)}
    corner = max(points, key=lambda vertex: tuple(points[vertex]))
    if what == "hole":
        x, y, z = outline_middle(model, face)
        punch_hole(model, face, (7, y, z), .3)
    elif what == "corner":
        model.move_point(corner, *(points[corner]+(1, 0, 0)))
    elif what == "turned":
        reverse_face(model, face)
    else:
        model.split_edge(max(edges, key=model.edge_length), .5)
    refused(model, sketch, DEEPER, "without a feature", "conflicting", "face structure", "not one-to-one")


SHIFTS = {
    "geometry.copy": {"matrix": [[1, 0, 0, 0], [0, 1, 0, 50], [0, 0, 1, 40], [0, 0, 0, 1]]},
    "geometry.mirror": {"plane_point": [0, 0, 20], "plane_normal": [0, 0, 2]},
    "geometry.pattern.linear": {"direction": [0, 1, 1], "spacing": 40., "count": 2},
    "geometry.pattern.circular": {"axis_point": [50, 0, 0], "axis_direction": [0, 1, 0], "angle_step": .7, "count": 2},
    "geometry.pattern.rectangular": {"directions": [[0, 0, 3], [0, 2, 0]], "spacings": [40, 30], "counts": [2, 1]},
    "geometry.pattern.transforms": {"matrices": [[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 40], [0, 0, 0, 1]], [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 80], [0, 0, 0, 1]]]},
}


@pytest.mark.parametrize("later", [None, "geometry.transform", "geometry.reverse", "moved", "edited", "deck corner"])
@pytest.mark.parametrize("kind", SHIFTS)
def test_copies_of_a_plate_with_three_corners(kind, later):
    """A corner of a copy that was moved by hand is noticed; a copy that a feature or a new parameter moves is not taken for one."""
    model, _at, _line, web, sketch = deck_and_web()
    features = model.features
    points = [FeatureOutputRef(features.append("geometry.point", parameters={"position": at}).feature_id, "point", "vertex")
              for at in ((0, 0, -3), (5, 0, -6), (10, 0, -3))]
    third = features.append("geometry.plate", inputs={"vertices": tuple(points)})
    copy = features.append(kind, inputs={"entities": (FeatureOutputRef(third.feature_id, "face", "face"),)}, parameters=SHIFTS[kind])
    assert model.regenerate_features().success
    name = max(key for key, ref in features.get(copy.feature_id).outputs.items() if ref.kind == "face")
    face = FeatureOutputRef(copy.feature_id, name, "face")
    if later == "geometry.transform":
        features.append(later, inputs={"entities": (face,)}, parameters={"matrix": [[1, 0, 0, 7], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]})
    elif later == "geometry.reverse":
        features.append(later, inputs={"entity": (face,)})
    assert model.regenerate_features().success
    model = reload(model)
    features = model.features
    identifier = features.get(copy.feature_id).outputs[name].id
    if later == "moved":
        vertex = model.edges[model.faces[identifier].loop[0].edge].start
        model.move_point(vertex, *(np.asarray(model.vertex_position(vertex))+(0, 0, .25)))
        return refused(model, sketch, DEEPER, "without a feature")
    if later == "edited" and kind == "geometry.copy":
        features.update(copy.feature_id, parameters={"matrix": [[1, 0, 0, 0], [0, 1, 0, 60], [0, 0, 1, 40], [0, 0, 0, 1]]})
    if later == "deck corner":
        features.update(points[0].feature_id, parameters={"position": (0, 0, -4)})
    before = model.face_normal(identifier, .5, .5)
    report = redraw(model, sketch, DEEPER)
    assert report.success, report.diagnostic
    now, = model.resolve_ref(EntityRef("face", identifier))
    assert np.allclose(model.face_normal(now.id, .5, .5), before)
    assert len(areas_of(model)) == 3+sum(ref.kind == "face" for ref in features.get(copy.feature_id).outputs.values())


@pytest.mark.parametrize("kind", ["geometry.reverse", "geometry.transform", "geometry.trim_hole"])
@pytest.mark.parametrize("which", ["web", "far", "copy", "plain web"])
def test_a_feature_can_turn_move_or_trim_a_plate_and_be_taken_away_again(which, kind):
    from anygeometry.face_measures import face_area_centroid
    if which == "plain web":
        model, face = plate()
        corners = {tuple(model.vertex_position(vertex)[:2]): vertex for vertex in model.vertices}
        target = EntityRef("face", model.add_plate([corners[10, 0], corners[0, 0], *(model.add_point(x, 0, -3) for x in (0, 10))]))
        model.features.capture_baseline(model)
        sketch, _cut = second_cut(model, EntityRef("face", face), ((2, -1), (4, -1), (4, 1), (2, 1)))
    else:
        model, _at, _line, web, sketch = deck_and_web()
        target = FeatureOutputRef((web if which != "far" else far_plate(model)[0]).feature_id, "face", "face")
        assert model.regenerate_features().success
        if which == "copy":
            copy = model.features.append("geometry.copy", inputs={"entities": (target,)}, parameters=SHIFTS["geometry.copy"])
            assert model.regenerate_features().success
            target, = (FeatureOutputRef(copy.feature_id, key, "face") for key, ref in model.features.get(copy.feature_id).outputs.items() if ref.kind == "face")
    its, = model.resolve_ref(model.features.get(target.feature_id).outputs[target.output_key] if which != "plain web" else target)

    def states():
        return [np.array([*face_area_centroid(model, face)[1], *model.face_normal(face, .1, .1), face_area_centroid(model, face)[0]]) for face in model.faces]

    def there(state):
        return sum(np.allclose(item, state) for item in states()) == 1
    first, count = states()[list(model.faces).index(its.id)], len(model.faces)
    middle = first[:3]
    if which in ("web", "plain web") and kind == "geometry.transform":
        return                                                      # it would move the edge of the deck too
    feature = model.features.append(kind, inputs={"entities" if kind.endswith("transform") else "entity" if kind.endswith("reverse") else "face": (target,)},
                                    parameters={"geometry.reverse": {}, "geometry.trim_hole": {"centre": [float(at) for at in middle], "radius": .4},
                                                "geometry.transform": {"matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 20], [0, 0, 0, 1]]}}[kind])
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    model = reload(model)
    its, = model.resolve_ref(its)
    changed = states()[list(model.faces).index(its.id)]
    assert not there(first) and len(model.faces) == count
    report = redraw(model, sketch, DEEPER)
    if which == "plain web" and kind != "geometry.reverse" and not report.success:
        assert "checkpoint" in report.diagnostic
        return
    assert report.success, report.diagnostic
    assert there(changed) and len(model.faces) == count
    model.features.remove(feature.feature_id)
    report = redraw(model, sketch, SOMEWHERE["along"])
    if which == "copy" and kind != "geometry.trim_hole" or kind == "geometry.transform" or (which, kind) == ("plain web", "geometry.reverse"):
        assert report.success, report.diagnostic
        assert there(first) and len(model.faces) == count
    else:                                                           # as on main; the last one is refused there only for a notch that was made again
        assert any(text in report.diagnostic for text in ("conflicting", "without a feature", "unresolved descendant"))
        assert there(changed)


@pytest.mark.parametrize("points", [DEEPER, SOMEWHERE["far edge"], SOMEWHERE["along"]])
@pytest.mark.parametrize("which", ["web", "far"])
@pytest.mark.parametrize("make", ["plain", "features"])
def test_an_edit_does_not_turn_a_plate_back(make, which, points):
    from anygeometry.editing import reverse_face
    if make == "plain":
        model, face = plate()
        corners = {tuple(model.vertex_position(vertex)[:2]): vertex for vertex in model.vertices}
        low = [model.add_point(x, 0, -3) for x in (0, 10)]
        web = model.add_plate([corners[10, 0], corners[0, 0], *low])
        far = model.add_plate(model.add_points(((30, 0, 0), (40, 0, 0), (40, 10, 0), (30, 10, 0))))
        model.features.capture_baseline(model)
        sketch, _cut = second_cut(model, EntityRef("face", face), ((2, -1), (4, -1), (4, 1), (2, 1)))
        turned = web if which == "web" else far
    else:
        model, _at, _line, web, sketch = deck_and_web()
        far, _points = far_plate(model)
        turned, = now(model, web if which == "web" else far)
    turned, = (ref.id for ref in model.resolve_ref(EntityRef("face", turned)))
    reverse_face(model, turned)
    refused(model, sketch, points, "without a feature", "conflicting", "turned later")


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("kind", ["split_face", "strip_face"])
def test_a_plate_divided_by_a_feature_does_not_stop_an_edit(kind, when):
    def built(points):
        model, _at, _line, web, _none = deck_and_web("deck", None)
        deck = next(record for record in model.features.records if record.kind == "geometry.face" and record.feature_id != web.feature_id)

        def divide():
            model.features.append(f"geometry.{kind}", inputs={"face": (FeatureOutputRef(web.feature_id, "face", "face"),)}, parameters={
                "split_face": {"axis": 0, "fraction": .2}, "strip_face": {"axis": 0, "count": 2}}[kind])
            report = model.regenerate_features()
            assert report.success, report.diagnostic
        if when == "before":
            divide()
        sketch, _cut = second_cut(model, FeatureOutputRef(deck.feature_id, "face", "face"), points)
        if when == "after":
            divide()
        return model, sketch
    model, sketch = built(((2, -1), (4, -1), (4, 1), (2, 1)))
    for points in (DEEPER, SOMEWHERE["far edge"]):
        model = reload(model)
        report = redraw(model, sketch, points)
        assert report.success, report.diagnostic
        assert areas_of(model) == areas_of(built(points)[0])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("source_too", [False, True])
@pytest.mark.parametrize("make", ["plain", "features"])
def test_a_notch_in_the_copy_can_be_edited(make, source_too, kind):
    from anygeometry import SketchDefinition

    def built(first, second):
        model, sketch, copy = plates_with_a_copy(make, kind, "deck", "after" if source_too else "before", first)
        key, = (key for key, ref in model.features.get(copy.feature_id).outputs.items()
                if ref.kind == "face" and abs(outline_middle(model, ref.id)[2]) > 5)
        y = 50 if kind == "copy" else 0
        d = SketchDefinition({str(i): (a, b+y) for i, (a, b) in enumerate(second)}, tuple(map(str, range(4))))
        at = model.features.append("geometry.sketch.plane", parameters=d.to_parameters() | {
            "plane": {"origin": [0, 0, 40], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}})
        model.features.append("geometry.sketch.cut", parameters={"wire_sizes": [4], "wire_ids": [], "sketch_feature_id": at.feature_id}, inputs={
            "target": (FeatureOutputRef(copy.feature_id, key, "face"),),
            "profile": tuple(FeatureOutputRef(at.feature_id, name, "edge") for name in sketch_wire_edge_keys(d)[0])})
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        return model, sketch, at, y
    first, second, other = ((2, -1), (4, -1), (4, 1), (2, 1)), ((6, -1), (8, -1), (8, 1), (6, 1)), ((6, -1), (8, -1), (8, 3), (6, 3))
    model, sketch, at, y = built(first, second)
    model = reload(model)
    report = redraw(model, at, tuple((a, b+y) for a, b in other))
    assert report.success, report.diagnostic
    assert areas_of(model) == areas_of(built(first, other)[0])
    report = redraw(model, sketch, DEEPER)
    assert report.success, report.diagnostic
    assert areas_of(model) == areas_of(built(DEEPER, other)[0]) and all(record.state == "ok" for record in model.features.records)


@pytest.mark.parametrize("kind", ["copy", "mirror"])
def test_the_copy_of_a_corner_of_the_opening_moves_with_the_opening(kind):
    model, _at, _line, web, sketch = deck_and_web("deck", ((8, -1), (10, -1), (10, 1), (8, 1)))
    parameters = {"matrix": [[1, 0, 0, 0], [0, 1, 0, -5], [0, 0, 1, 0], [0, 0, 0, 1]]} if kind == "copy" else {
        "plane_point": [0, -5, 0], "plane_normal": [0, 1, 0]}
    copy = model.features.append(f"geometry.{kind}", inputs={"entities": (FeatureOutputRef(web.feature_id, "face", "face"),)}, parameters=parameters)
    assert model.regenerate_features().success
    model = reload(model)
    report = redraw(model, sketch, ((7, -1), (10, -1), (10, 1), (7, 1)))
    assert report.success, report.diagnostic
    y = -5 if kind == "copy" else -10
    assert any(np.allclose(model.vertex_position(ref.id), (7, y, 0)) for ref in model.features.get(copy.feature_id).outputs.values() if ref.kind == "vertex")


@pytest.mark.parametrize("kind", ["point", "line", "plate"])
@pytest.mark.parametrize("make", ["plain", "from the cut on"])
def test_a_later_feature_can_be_deleted(make, kind):
    if make == "plain":
        model, face = plate()
        model.features.capture_baseline(model)
        sketch, cut = second_cut(model, EntityRef("face", face), ((2, -1), (4, -1), (4, 1), (2, 1)))
    else:
        model, (sketch,) = box_cuts(((2, -1, 4, 1),))
    before = (len(model.faces), len(model.edges), len(model.vertices))
    points = [model.features.append("geometry.point", parameters={"position": [20+i, i*i, 0]}) for i in range(3)]
    ports = tuple(FeatureOutputRef(point.feature_id, "point", "vertex") for point in points)
    if kind == "line":
        model.features.append("geometry.line", inputs={"start": ports[:1], "end": ports[1:2]})
    elif kind == "plate":
        model.features.append("geometry.plate", inputs={"vertices": ports})
    assert model.regenerate_features().success
    model = reload(model)
    model.features.remove(points[0].feature_id, cascade=True)
    model = reload(model)
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    assert (len(model.faces), len(model.edges), len(model.vertices)) == (before[0], before[1], before[2]+2)
    model.add_point(50, 0, 0)                                       # what was added by hand is still not lost
    assert redraw(model, sketch, DEEPER).success or make == "plain"
    if make == "plain":
        refused(model, sketch, DEEPER, "added later")


@pytest.mark.parametrize("what", ["deleted plate", "divided edge", "deleted edge"])
def test_an_edit_does_not_bring_back_what_was_taken_away_from_the_first_state(what):
    model, face = plate()
    other = model.add_plate(model.add_points(((30, 0, 0), (40, 0, 0), (40, 10, 0), (30, 10, 0))))
    line = model.add_line(model.add_point(50, 0, 0), model.add_point(50, 9, 0))
    model.features.capture_baseline(model)
    sketch, _cut = second_cut(model, EntityRef("face", face), ((2, -1), (4, -1), (4, 1), (2, 1)))
    if what == "deleted plate":
        model.remove_face(other)
    elif what == "divided edge":
        model.split_edge(model.faces[other].loop[0].edge, .5)
    else:
        model.remove_edge(line)
    refused(model, sketch, DEEPER, "without a feature", "surviving entity")


@pytest.mark.parametrize("plain", [False, True])
def test_an_opening_can_be_moved_over_a_corner_or_an_edge_that_something_else_uses(plain):
    from anygeometry.face_measures import face_area_centroid
    def made(box):
        if plain:
            model, face = plate()
            corners = [EntityRef("vertex", vertex) for vertex in sorted(model.vertices)]
            line = edge_there(model, (5, 10))
            model.features.capture_baseline(model)
            target = EntityRef("face", face)
        else:
            model, _ = box_cuts(())
            assert model.regenerate_features().success
            records = model.features.records
            target = FeatureOutputRef(records[-1].feature_id, "face", "face")
            line, = (FeatureOutputRef(record.feature_id, "edge", "edge") for record in records if record.kind == "geometry.line"
                     and model.features.resolve(FeatureOutputRef(record.feature_id, "edge", "edge"), model) == (edge_there(model, (5, 10)),))
        x0, y0, x1, y1 = box
        wall = model.features.append("geometry.extrude", inputs={"edges": (line,)}, parameters={"vector": [0, 0, 2]})
        assert model.regenerate_features().success
        sketch, cut = second_cut(model, target, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        return model, sketch, cut
    for first, then in (((3, 6, 5, 8), (3, 6, 5, 11)), ((3, -1, 5, 2), (3, 8, 5, 11)), ((8, -1, 10, 11), (8, -1, 10, 9))):
        model, sketch, cut = made(first)
        model = reload(model)
        x0, y0, x1, y1 = then
        report = redraw(model, sketch, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        assert report.success, (first, then, report.diagnostic)
        new, _, _cut = made(then)
        areas = [sorted(round(float(face_area_centroid(it, face)[0]), 9) for face in it.faces) for it in (model, new)]
        assert areas[0] == areas[1]
        from anygeometry.operations import punch_hole
        wall = next(face for face in model.faces if abs(model.face_normal(face, .5, .5)[2]) < .5)
        punch_hole(model, wall, tuple(np.mean([model.vertex_position(model.edges[use.edge].start) for use in model.faces[wall].loop], axis=0)), .2)
        x0, y0, x1, y1 = first
        refused(model, sketch, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), "without a feature", "face structure", "not be as")


def wall_on_the_notched_edge(plain, box):
    """A wall is made from the edge after the notch: one part of the wall for each part of the edge."""
    if plain:
        model, face = plate()
        line = edge_there(model, (5, 0))
        model.features.capture_baseline(model)
        target = EntityRef("face", face)
    else:
        model, _ = box_cuts(())
        assert model.regenerate_features().success
        target = FeatureOutputRef(model.features.records[-1].feature_id, "face", "face")
        line = FeatureOutputRef(next(record.feature_id for record in model.features.records if record.kind == "geometry.line"), "edge", "edge")
    x0, y0, x1, y1 = box
    sketch, _cut = second_cut(model, target, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    wall = model.features.append("geometry.extrude", inputs={"edges": (line,)}, parameters={"vector": [0, 0, 2]})
    assert model.regenerate_features().success, model.features.get(wall.feature_id).diagnostic
    return model, sketch, wall


def wall_at(model, x):
    """The part of the wall whose lower edge has its middle at ``x``."""
    face, = (face for face in model.faces if any(np.allclose(model.sample_edge(use.edge, [.5])[0], (x, 0, 2)) for use in model.faces[face].loop))
    return EntityRef("face", face)


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("what", ["nothing", "tag", "sheet", "metadata", "group", "member"])
def test_what_is_on_a_wall_from_a_divided_edge_does_not_go_to_another_part_of_it(what, plain):
    def give(model, x):
        wall = wall_at(model, x)
        if what == "tag":
            model.tag(wall, "it")
        elif what == "sheet":
            model.add_sheet((wall.id,), name="it")
        elif what == "metadata":
            model.set_face_metadata(wall.id, {"thickness": 9})
        elif what == "group":
            model.add_to_group("it", [wall])
        elif what == "member":
            model.add_member((next(use.edge for use in model.faces[wall.id].loop
                                   if np.allclose(model.sample_edge(use.edge, [.5])[0], (x, 0, 2))),), name="it")
    inside, notch, moved = (2, 2, 4, 3), (2, -1, 4, 1), (3, -1, 6, 1)
    for first, then, x in ((notch, inside, 1), (notch, inside, 7), (inside, notch, 5)):
        model, sketch, _wall = wall_on_the_notched_edge(plain, first)
        give(model, x)
        x0, y0, x1, y1 = then
        points = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        if what == "nothing":
            model = reload(model)
            report = redraw(model, sketch, points)
            assert report.success, report.diagnostic
            assert sum(abs(model.face_normal(face, .5, .5)[2]) < .5 for face in model.faces) == (1 if then == inside else 3)
        else:
            refused(model, sketch, points, "it is not certain what", "would not be as", "lacks one exact")
    model, sketch, _wall = wall_on_the_notched_edge(plain, notch)   # the same parts in another place
    give(model, 7)
    x0, y0, x1, y1 = moved
    if plain and what != "nothing":
        refused(model, sketch, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), "first state")
        return
    model = reload(model)
    report = redraw(model, sketch, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    assert report.success, report.diagnostic
    wall = wall_at(model, 8)
    if what == "tag":
        assert tagged(model, "it") == [wall]
    elif what == "metadata":
        assert [dict(model.faces[face].metadata) for face in sorted(model.faces) if model.faces[face].metadata] == [{"thickness": 9}]
        assert dict(model.faces[wall.id].metadata) == {"thickness": 9}
    elif what == "group":
        assert model.resolve_ref(next(iter(model.groups["it"]))) == (wall,)
    elif what == "sheet":
        sheet, = (sheet for sheet in model.sheets.values() if sheet.name == "it")
        assert [model.face_uses[use].face_id for use in sheet.face_use_ids] == [wall.id]
    elif what == "member":
        member, = model.members.values()
        assert [model.sample_edge(model.member_edge_uses[use].edge_id, [.5])[0].tolist() for use in member.edge_use_ids] == [[8, 0, 2]]


def test_an_edit_where_openings_cross_outside_the_plate_that_is_left():
    model, _ = box_cuts(())
    target = FeatureOutputRef(model.features.records[-1].feature_id, "face", "face")
    sketches = []
    for (x0, y0, x1, y1), pick in (((-1, 3.5, 11, 4.5), 0), ((7, -1, 8.5, 11), 0), ((0, 3, 9.5, 9.5), None)):
        sketch, cut = second_cut(model, target, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        sketches.append(sketch)
        if pick is not None:
            target = FeatureOutputRef(cut.feature_id, sorted(model.features.get(cut.feature_id).outputs)[pick], "face")
    model = reload(model)
    report = redraw(model, sketches[0], ((-1, 4), (11, 4), (11, 5), (-1, 5)))
    assert report.success, report.diagnostic
    assert not any(not model.edges_using_vertex(vertex) and not model.control_edges_using_vertex(vertex) and np.allclose(
        model.vertex_position(vertex)[1], 3.5) for vertex in model.vertices)


@pytest.mark.parametrize("middle,goes", [((5, 10), True), ((10, 5), True), ((0, 5), True), ((1, 0), True), ((7, 0), True), ((2, .5), False)])
def test_a_point_tied_to_an_edge_that_stays_as_it_is_does_not_stop_an_edit(middle, goes):
    from anygeometry.structural import AttachmentEvidence, AttachmentKind, ParameterRange
    model, (sketch,) = box_cuts(((2, -1, 4, 1),))
    edge = edge_there(model, middle)
    place = model.sample_edge(edge.id, [.3])[0]
    model.add_attachment(None, AttachmentKind.VERTEX_ON_EDGE, "edge", edge.id, ParameterRange.point(0), (ParameterRange.point(.3),),
                         source_kind="vertex", source_id=model.add_point(*place), evidence=AttachmentEvidence.EXACT)
    model = reload(model)
    if not goes:
        refused(model, sketch, DEEPER, "attachments")
        return
    report = redraw(model, sketch, DEEPER)
    assert report.success, report.diagnostic
    tie, = model.attachments.values()
    assert np.allclose(model.sample_edge(tie.target_id, [tie.target_parameters[0].start])[0], place)
    assert tie.target_id == edge_there(model, middle).id


def test_a_change_of_another_plate_does_not_stop_an_edit():
    model = GeometryModel()
    model.features.capture_baseline(model)
    model.features.append("geometry.point", parameters={"position": [0, 0, 9]})
    sketches, cuts = [], []
    for x in (0, 20):
        points = tuple(FeatureOutputRef(model.features.append("geometry.point", parameters={"position": [x+a, b, 0]}).feature_id, "point", "vertex")
                       for a, b in ((0, 0), (10, 0), (10, 10), (0, 10)))
        base = model.features.append("geometry.plate", inputs={"vertices": points})
        sketch, cut = second_cut(model, FeatureOutputRef(base.feature_id, "face", "face"), ((x+2, -1), (x+4, -1), (x+4, 1), (x+2, 1)))
        sketches.append(sketch)
        cuts.append(cut)
    face, = model.features.resolve(FeatureOutputRef(cuts[0].feature_id, "face", "face"), model)
    change_directly(model, face.id, "hole")
    left = area(model, face.id)
    assert redraw(model, sketches[1], ((22, -1), (24, -1), (24, 2), (22, 2))).success
    assert area(model, face.id) == left


def test_a_point_that_shapes_an_arc_of_the_opening_does_not_leave_the_plate_with_what_is_on_it():
    from anygeometry import SketchEntity, SketchWire

    def round_opening(y):
        points = {str(i): (4+np.cos(i*np.pi/4), y+np.sin(i*np.pi/4)) for i in range(8)}
        arcs = tuple(SketchEntity(f"a{i}", "arc", tuple(str(j % 8) for j in range(2*i, 2*i+3))) for i in range(4))
        return SketchDefinition(points, version=2, entities=arcs, wires=(SketchWire("A", tuple(arc.id for arc in arcs), True),))
    model, *_, base = authored(((8, 3), (9, 3), (9, 4), (8, 4)))
    sketch, _cut = named_cut(model, base, round_opening(.5), ("A",))
    point, = (EntityRef("vertex", edge.curve.via_vertex) for edge in model.edges.values()
              if hasattr(edge.curve, "via_vertex") and model.faces_using_edge(edge.id)
              and np.allclose(model.vertex_position(edge.curve.via_vertex), (4+.5**.5, .5+.5**.5, 0)))
    model.tag(point, "it")
    model.features.update(sketch.feature_id, parameters=round_opening(.6).to_parameters() | FLAT)
    assert model.regenerate_features().success
    point, = tagged(model, "it")
    assert np.allclose(model.vertex_position(point.id), (4+.5**.5, .6+.5**.5, 0))
    model.features.update(sketch.feature_id, parameters=round_opening(-.8).to_parameters() | FLAT)
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "it is not certain what" in report.diagnostic, report.diagnostic
    assert content(model) == before


@pytest.mark.parametrize("what", ["tag", "group"])
def test_two_openings_that_share_a_span_in_another_way_do_not_exchange_what_is_in_them(what):
    model, sketches = box_cuts(((2, -1, 4, 2), (4, -1, 6, 3)))
    for x in (3, 5):
        attach(model, what, edge_there(model, (x, 0)))
    for sketch, (a, b, top) in zip(sketches, ((5, 6, 2), (2, 5, 3))):
        model.features.update(sketch.feature_id, parameters=dict(model.features.get(sketch.feature_id).parameters) | {
            "points": {str(i): p for i, p in enumerate(((a, -1), (b, -1), (b, top), (a, top)))}})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "it is not certain what" in report.diagnostic, report.diagnostic
    assert content(model) == before


def refused_box(model, sketch, box, *why):
    """The edit is refused with these words, and the model is as it was."""
    parameters = model.features.get(sketch.feature_id).parameters
    x0, y0, x1, y1 = box
    model.features.update(sketch.feature_id, parameters=dict(parameters) | {
        "points": {str(i): p for i, p in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))}})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and all(word in str(report.diagnostic) for word in why), report.diagnostic
    assert content(model) == before
    model.features.update(sketch.feature_id, parameters=parameters)
    assert model.regenerate_features().success


def attach(model, what, ref):
    if what == "tag":
        model.tag(ref, "it")
    elif what == "group":
        model.add_to_group("it", [ref])
    else:
        model.add_member((ref.id,), name="it")


def where_it_is(model, what):
    """The middles of the edges that ``attach`` has put something on, now."""
    if what == "tag":
        refs = tagged(model, "it")
    elif what == "group":
        refs = model.groups["it"]
    else:
        refs = [EntityRef("edge", model.member_edge_uses[use].edge_id) for member in model.members.values() for use in member.edge_use_ids]
    return sorted(tuple(model.sample_edge(ref.id, [.5])[0][:2].round(9).tolist()) for ref in refs)


@pytest.mark.parametrize("what", ["tag", "group", "beam"])
def test_a_line_of_the_sketch_for_another_use_does_not_take_what_is_on_a_wall(what):
    """Review round 12, finding 1: the notch moves by its width, to where a line for another use lies."""
    from anygeometry import SketchEntity, SketchWire

    def drawing(x):
        d = named_boxes([("A", x, x+2, 4)])
        return SketchDefinition(dict(d.points) | {"u": (4, -2), "v": (4, 5)}, version=2,
                                entities=(*d.entities, SketchEntity("tail", "line", ("u", "v"))),
                                wires=(*d.wires, SketchWire("tail", ("tail",), False)))
    model, *_rest, base = authored(((8, -1), (9, -1), (9, 1), (8, 1)))
    sketch, _cut = named_cut(model, base, drawing(2), ("A",))
    old = edge_there(model, (4, 2))
    attach(model, what, old)
    model.features.update(sketch.feature_id, parameters=drawing(4).to_parameters() | FLAT)
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    model = reload(model)
    assert where_it_is(model, what) == [(6, 2)] and model.resolve_ref(old) == (edge_there(model, (6, 2)),)


@pytest.mark.parametrize("what", ["tag", "group", "beam"])
@pytest.mark.parametrize("boxes, which, box, on", [
    (((2, -1, 4, 4), (4, -1, 5, 3)), 1, (6, -1, 7, 4), (4, 1.5)),        # review round 12, finding 2: the second one leaves
    (((2, -1, 4, 4), (4, -1, 5, 3)), 1, (6, -1, 7, 4), (4, 3.5)),        # what is on the rest of that wall
    (((2, -1, 4, 4), (4, -1, 5, 4)), 1, (6, -1, 7, 4), (4, 2)),          # they share the whole wall
    (((2, -1, 4, 4), (4, -1, 5, 4)), 0, (1, -1, 3, 4), (4, 2)),          # the first one leaves
    (((1, -1, 2, 1), (4, -1, 5, 1)), 0, (6, -1, 7, 1), (3, 0)),          # one jumps over the other; between them
    (((1, -1, 2, 1), (4, -1, 5, 1)), 0, (6, -1, 7, 1), (1.5, 0)),        # in the opening that jumps
    (((2, -1, 4, 1),), 0, (2, 2, 4, 3), (1, 0)),                         # goes inside; on the part left of it
    (((2, -1, 4, 1),), 0, (2, 2, 4, 3), (3, 0)),                         # on the part in it
    (((2, -1, 4, 1),), 0, (2, -1, 4, 11), (3, 1)),                       # right across: the wall is gone
    (((2, -1, 4, 4), (1, 1, 3, 2)), 1, (.5, 1, 1.5, 2), (2, .5)),        # leaves the wall; on one part of it
])
def test_an_edit_is_refused_where_it_is_not_certain_what_something_is_on(boxes, which, box, on, what):
    model, sketches = box_cuts(boxes)
    attach(model, what, edge_there(model, on))
    refused_box(model, sketches[which], box, "it is not certain", {"tag": "tag 'it'", "group": "group 'it'", "beam": "member 1"}[what])
    assert where_it_is(model, what) == [on]


@pytest.mark.parametrize("what", ["tag", "group"])
@pytest.mark.parametrize("boxes, which, box, on, after", [
    (((2, -1, 4, 1),), 0, (2, 2, 4, 3), [(1, 0), (3, 0), (7, 0)], [(5, 0)]),
    (((1, -1, 2, 1), (4, -1, 5, 1)), 0, (6, -1, 7, 1), [(.5, 0), (1.5, 0), (3, 0), (4.5, 0), (7.5, 0)],
     [(2, 0), (4.5, 0), (5.5, 0), (6.5, 0), (8.5, 0)]),
    (((2, -1, 4, 4), (1, 1, 3, 2)), 1, (.5, 1, 1.5, 2), [(2, .5), (2, 1.5), (2, 3)], [(2, 2)]),
    (((2, -1, 4, 4), (1, 1, 3, 2)), 0, (4, -1, 6, 5), [(2, .5), (2, 1.5), (2, 3)], [(4, 2.5)]),
])
def test_what_is_on_all_of_an_edge_or_wall_stays_on_all_of_it(boxes, which, box, on, after, what):
    model, sketches = box_cuts(boxes)
    for middle in on:
        attach(model, what, edge_there(model, middle))
    redraw_box(model, sketches[which], box)
    assert where_it_is(reload(model), what) == after


def test_the_parts_of_a_line_that_is_drawn_the_other_way_are_not_mixed_up():
    """The bottom of the wall stays the bottom when the notch is drawn round the other way: that part has not moved."""
    boxes = ((2, -1, 4, 4), (1, 1, 3, 2))

    def drawn(x, turned):
        points = ((x, -1), (x+2, -1), (x+2, 4), (x, 4))
        return points[::-1] if turned else points                                                # the side walls run down, not up
    for x in (2, 2.25):
        model, sketches = box_cuts(boxes)
        model.tag(edge_there(model, (2, .5)), "bottom")
        report = redraw(model, sketches[0], drawn(x, True))
        if report.success:
            assert [tuple(model.sample_edge(ref.id, [.5])[0][:2]) for ref in tagged(model, "bottom")] == [(x, .5)]
        else:
            assert "it is not certain" in str(report.diagnostic)


@pytest.mark.parametrize("what", ["tag", "group", "beam"])
@pytest.mark.parametrize("inside", [True, False])
def test_a_side_that_is_drawn_with_a_new_line_does_not_lose_what_is_on_it_without_a_word(inside, what):
    from anygeometry import SketchEntity, SketchWire
    model, *_rest, base = authored(((8, 1), (9, 1), (9, 2), (8, 2)))
    first = rectangle_points(2, 4) if not inside else ((2, 1), (4, 1), (4, 3), (2, 3))

    def drawing(points, name):
        ids = "abcd"
        lines = tuple(SketchEntity(name+p, "line", (p, q)) for p, q in zip(ids, ids[1:]+ids[:1]))
        return SketchDefinition(dict(zip(ids, points)), version=2, entities=lines, wires=(SketchWire("A", tuple(line.id for line in lines), True),))
    d = drawing(first, "old")
    sketch, cut = named_cut(model, base, d, ("A",))
    attach(model, what, edge_there(model, (4, 2) if inside else (4, .5)))
    d = drawing(((2, -1), (5, -1), (5, 3), (2, 3)), "new")
    parameters, profile = named_inputs(sketch, d, ("A",))
    model.features.update(sketch.feature_id, parameters=d.to_parameters() | FLAT)
    model.features.update(cut.feature_id, parameters=parameters, inputs=dict(cut.inputs) | {"profile": profile})
    before = content(model)
    report = model.regenerate_features()
    assert not report.success and "it is not certain" in str(report.diagnostic), report.diagnostic
    assert content(model) == before


def test_what_is_on_a_part_of_a_round_side_goes_along():
    """One of the two arcs is over the edge with its middle, so that it has a part on each side of the opening."""
    from anygeometry import SketchEntity, SketchWire

    def drawing(x, r):
        at = [(x+r*math.cos(.3+i*math.pi/2), 1+r*math.sin(.3+i*math.pi/2)) for i in range(4)]
        return SketchDefinition(dict(zip("abcd", at)), version=2, entities=(
            SketchEntity("over", "arc", tuple("abc")), SketchEntity("under", "arc", tuple("cda"))), wires=(SketchWire("A", ("over", "under"), True),))
    model, *_rest, base = authored(((8, 3), (9, 3), (9, 4), (8, 4)))
    sketch, _cut = named_cut(model, base, drawing(4, 1.5), ("A",))

    def low():
        return {edge: float(model.sample_edge(edge, [.5])[0][0]) for face in model.faces.values() for use in face.loop
                for edge in (use.edge,) if 0 < model.sample_edge(edge, [.5])[0][1] < .9 and not np.ptp(model.sample_edge(edge, [0., 1.])[:, 0]) > 1
                and np.ptp(model.sample_edge(edge, [0., 1.])[:, 0]) > 0}
    left, right = sorted(low(), key=low().get)
    model.tag(EntityRef("edge", left), "left")
    model.tag(EntityRef("edge", right), "right")
    for x, r in ((5, 1.5), (5, 1.75), (3, 1.25)):
        model.features.update(sketch.feature_id, parameters=drawing(x, r).to_parameters() | FLAT)
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        model = reload(model)
        left, right = sorted(low(), key=low().get)
        assert tagged(model, "left") == [EntityRef("edge", left)] and tagged(model, "right") == [EntityRef("edge", right)]


@pytest.mark.parametrize("direct", [True, False])
def test_the_edges_of_another_plate_on_a_line_of_the_sketch_stay_where_they_are(direct):
    """The wall of the notch, drawn on past the plate, meets a notch in another plate with a beam on the edge part that is open."""
    def deep(x):
        d = named_boxes([("A", x, x+2, 1)])
        return SketchDefinition(dict(d.points) | {"A0": (x, -10), "A1": (x+2, -10)}, version=2, entities=d.entities, wires=d.wires)
    model, *_rest, inside = authored(moved(INSIDE, 3))
    if direct:
        other = model.add_plate(model.add_points([(2, -8, 0), (5, -8, 0), (5, -3, 0), (2, -3, 0)]))
        apply_sketch_cut(model, other, [draw(model, rectangle(1, -7, 3, -6))])
    else:
        points = [model.features.append("geometry.point", parameters={"position": p}) for p in ((2, -8, 0), (5, -8, 0), (5, -3, 0), (2, -3, 0))]
        ends = [FeatureOutputRef(point.feature_id, "point", "vertex") for point in points]
        lines = [model.features.append("geometry.line", inputs={"start": (a,), "end": (b,)}) for a, b in zip(ends, ends[1:]+ends[:1])]
        plate = model.features.append("geometry.face", inputs={
            "edges": tuple(FeatureOutputRef(line.feature_id, "edge", "edge") for line in lines)})
        second_cut(model, FeatureOutputRef(plate.feature_id, "face", "face"), ((1, -7), (3, -7), (3, -6), (1, -6)))
    marked, = (ref for ref, tags in model.tags.items() if LOOSE in tags)
    beam = model.add_member((marked.id,), name="beam")
    sketch, _cut = named_cut(model, inside, deep(2), ("A",))
    for x in (6, 2, 7):
        model.features.update(sketch.feature_id, parameters=deep(x).to_parameters() | FLAT)
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        model = reload(model)
        use, = model.members[beam].edge_use_ids
        edge = model.member_edge_uses[use].edge_id
        assert sorted(model.sample_edge(edge, [0., 1.])[:, 1]) == [-7, -6] and set(model.sample_edge(edge, [0., 1.])[:, 0]) == {2}
        assert LOOSE in model.tags_for(EntityRef("edge", edge)) and spans(model) == sorted([(2, 2), (x, x+2)])


def test_two_cuts_that_mark_the_same_edge_part_take_only_their_own_mark_away():
    """The deck and the web on one edge, both with a notch from x=2 to 4."""
    model, _shared, deck, web, sketch, cut = authored(rectangle_points(2, 4))
    d = SketchDefinition(dict(zip("0123", ((2, 1), (4, 1), (4, -1), (2, -1)))), tuple("0123"))
    plane = {"plane": {"origin": [0, 0, 0], "normal": [0, 1, 0], "x_axis": [1, 0, 0]}}
    below = model.features.append("geometry.sketch.plane", parameters=d.to_parameters() | plane)
    model.features.append("geometry.sketch.cut", parameters={"wire_sizes": [4]}, inputs={
        "target": (FeatureOutputRef(web.feature_id, "face", "face"),),
        "profile": tuple(FeatureOutputRef(below.feature_id, key, "edge") for key in sketch_wire_edge_keys(d)[0])})
    assert model.regenerate_features().success
    assert spans(model) == [(2, 4)]
    for shape, marks in ((rectangle_points(6, 8), [(2, 4), (6, 8)]), (rectangle_points(2, 4), [(2, 4)]), (INSIDE, [(2, 4)]),
                         (rectangle_points(3, 5), [(2, 3), (3, 4), (4, 5)])):
        assert redraw(model, sketch, shape).success
        assert spans(model) == spans(reload(model)) == marks


def test_the_mark_of_a_cut_whose_history_is_gone_is_not_the_mark_of_a_new_cut():
    """A model saved without its history keeps the marks; the cuts of a new history get the numbers of the old ones again."""
    old, *_rest, gone = authored(rectangle_points(2, 4))
    model = from_dict(to_dict(old, include_features=False))
    model.features.capture_baseline(model)
    features = [model.features.append("geometry.point", parameters={"position": p})
                for p in ((20, 0, 0), (30, 0, 0), (30, 10, 0), (20, 10, 0), *((40+i, 0, 0) for i in range(gone.feature_id-11)))]
    ends = [FeatureOutputRef(point.feature_id, "point", "vertex") for point in features[:4]]
    lines = [model.features.append("geometry.line", inputs={"start": (a,), "end": (b,)}) for a, b in zip(ends, ends[1:]+ends[:1])]
    plate = model.features.append("geometry.face", inputs={
        "edges": tuple(FeatureOutputRef(line.feature_id, "edge", "edge") for line in lines)})
    sketch, cut = named_cut(model, plate, named_boxes([("A", 22, 24, 1)]), ("A",))
    assert cut.feature_id == gone.feature_id
    for a in (26, 23, 22):
        model = reload(model)
        model.features.update(sketch.feature_id, parameters=named_boxes([("A", a, a+2, 1)]).to_parameters() | FLAT)
        cut = model.features.get(cut.feature_id)
        model.features.update(cut.feature_id, parameters={key: cut.parameters[key] for key in ("wire_ids", "wire_sizes")})
        assert model.regenerate_features().success
        assert spans(model) == [(2, 4), (a, a+2)]


def test_the_area_that_two_pieces_have_in_common():
    from anygeometry._cut_lineage import _area, _common_area, _domain
    from anygeometry.surfaces import Plane

    def circle(x, y, radius):
        turn = [(x+radius*np.cos(a), y+radius*np.sin(a), 0.) for a in np.radians(range(0, 361, 60))]
        return [[turn[0:3], turn[2:5], turn[4:7]]]

    def box(x0, y0, x1, y1):
        points = [(x0, y0, 0.), (x1, y0, 0.), (x1, y1, 0.), (x0, y1, 0.)]
        return [[list(pair) for pair in zip(points, points[1:]+points[:1])]]
    half = np.pi/2
    for first, second, area in (
            (box(0, 0, 4, 4), box(2, 1, 9, 3), 4), (box(0, 0, 4, 4), box(0, 0, 4, 4), 16), (box(0, 0, 4, 4), box(4, 0, 5, 4), 0),
            (box(0, 0, 4, 4), box(1, 0, 2, 4), 4), (box(0, 0, 4, 4), circle(4, 2, 1), half), (box(0, 0, 4, 4), circle(3, 2, 1), 2*half),
            (circle(8.5, 1, 2.5), circle(6.5, 1, .5), half/2), (circle(0, 0, 1), circle(0, 0, 1), 2*half),
            (box(0, 0, 4, 4), circle(5, 2, 1), 0), (box(0, 0, 4, 4)+circle(2, 2, 1), box(0, 0, 2, 4), 8-half)):
        plates = [_domain(loops, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), 1e-9) for loops in (first, second)]
        assert all(_common_area(one, one, 1e-9) == pytest.approx(_area(one), abs=1e-9) for one in plates)
        assert _common_area(*plates, 1e-9) == pytest.approx(area, abs=1e-7)
        assert _common_area(*plates[::-1], 1e-9) == pytest.approx(area, abs=1e-7)
    tip = [(10., .1, 0.), (0., 0., 0.), (10., 0., 0.)]              # cut a micrometre from its sharp corner
    for first in range(3):
        turned = tip[first:]+tip[:first]
        plates = [_domain(loops, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)), 1e-9) for loops in (
            [[list(pair) for pair in zip(turned, turned[1:]+turned[:1])]], box(1e-6, -1, 12, 1))]
        assert _common_area(*plates, 1e-9) == pytest.approx(.5, abs=1e-6)


def test_a_part_in_the_opening_keeps_its_mark_when_the_plate_beside_it_has_an_opening_too():
    model, shared, _deck, web, sketch, _cut = authored(EDGE)
    points = ((1, 1), (2, 1), (2, 2), (1, 2))
    drawn = SketchDefinition(dict(zip("0123", points)), tuple("0123"))
    source = model.features.append("geometry.sketch.plane", parameters=drawn.to_parameters() | {
        "plane": {"origin": [0, 0, 0], "normal": [0, 1, 0], "x_axis": [1, 0, 0]}})
    model.features.append("geometry.sketch.cut", parameters={
        "wire_sizes": [4], "wire_ids": [], "sketch_feature_id": source.feature_id}, inputs={
        "target": (FeatureOutputRef(web.feature_id, "face", "face"),),
        "profile": tuple(FeatureOutputRef(source.feature_id, key, "edge") for key in sketch_wire_edge_keys(drawn)[0])})
    assert model.regenerate_features().success
    for shape, marks in ((moved(EDGE, 1), [False, True, False]), (INSIDE, [False]), (EDGE, [False, True, False])):
        assert redraw(model, sketch, shape).success
        for state in (model, reload(model)):
            assert [LOOSE in state.tags_for(EntityRef("edge", edge)) for edge in now(state, shared, "edge")] == marks


def test_the_metadata_of_a_plate_stays_on_what_is_left_of_it():
    model, *_rest, sketch, cut = authored(moved(ACROSS, 3.9))
    left, right = (FeatureOutputRef(cut.feature_id, key, "face") for key in ("face/0", "face/1"))
    for key, name in ((left, "P1"), (right, "P2")):
        model.set_face_metadata(model.features.resolve(key, model)[0].id, {"plate_code": name})
    for step in (2, .1):                                            # not by more than the width of the strip at a time
        assert redraw(model, sketch, moved(ACROSS, step)).success
    assert [dict(model.faces[model.features.resolve(key, model)[0].id].metadata) for key in (left, right)] == [
        {"plate_code": "P1"}, {"plate_code": "P2"}]
    assert not redraw(model, sketch, INSIDE).success                 # one plate cannot have both
    for step in (2, 3.9):
        assert redraw(model, sketch, moved(ACROSS, step)).success
    assert redraw(model, sketch, ((7.9, -1), (10.1, -1), (10.1, 11), (7.9, 11))).success     # nothing is left of the right piece
    ref, = model.features.resolve(left, reload(model))
    assert dict(reload(model).faces[ref.id].metadata) == {"plate_code": "P1"}


def test_a_second_cut_on_a_piece_that_the_first_one_divides_is_refused():
    model, *_rest, sketch, cut = authored(leg(4, 12))
    second_cut(model, FeatureOutputRef(cut.feature_id, "face/1", "face"), ((7, 1), (8, 1), (8, 2), (7, 2)))
    before = content(model)
    report = redraw(model, sketch, leg(4, 5))
    assert not report.success and "is on a piece of the plate that the edited cut" in str(report.diagnostic)
    assert content(model)["faces"] == before["faces"]


def test_a_piece_that_the_edit_does_not_touch_keeps_everything():
    """Only the small piece on the right is taken; the left one is the same face as before."""
    model, *_rest, sketch, cut = authored(moved(ACROSS, 3.9))
    left = FeatureOutputRef(cut.feature_id, "face/0", "face")
    model.add_to_group("left", model.features.resolve(left, model))
    model.add_sheet([now(model, cut, "face/0")[0]], name="left")
    sheets = sorted(sheet.name for sheet in model.sheets.values())
    assert redraw(model, sketch, ((7.9, -1), (10.1, -1), (10.1, 11), (7.9, 11))).success
    for state in (model, reload(model)):
        assert state.features.resolve(left, state) == state.group("left") and len(state.group("left")) == 1
        assert "left" in {sheet.name for sheet in state.sheets.values()} <= set(sheets)


def test_a_feature_can_be_put_on_a_piece_by_its_former_name():
    model, *_rest, sketch, cut = authored(ACROSS)
    assert redraw(model, sketch, EDGE).success
    _sketch, second = second_cut(model, FeatureOutputRef(cut.feature_id, "face/0", "face"), ((1, 2), (2, 2), (2, 3), (1, 3)))
    assert second.inputs["target"][0].output_key == "face"
    assert redraw(model, sketch, moved(EDGE, .1)).success


@pytest.mark.parametrize("make", [features, authored])
def test_a_name_for_a_wall_of_a_notch_stays_on_it(make):
    """The wall at x = 6 is a part of its sketch line first, then the whole line, then a part, then a side of a hole."""
    made = make(EDGE)
    model, sketch, cut = made[0], made[-2], made[-1]
    assert model.regenerate_features().success

    def wall():
        face = model.faces[now(model, cut)[0]]
        return {EntityRef("edge", use.edge) for loop in (face.loop, *face.holes) for use in loop
                if all(abs(p[0]-6) < 1e-9 for p in model.sample_edge(use.edge, [0., 1.]))}
    named, = wall()
    for points in (((4, -1), (6, .25), (6, 1), (4, 1)), EDGE, INSIDE, ((4, -1), (6, -1), (6, 2), (4, 2))):
        assert redraw(model, sketch, points).success
        assert set(model.resolve_ref(named)) == wall() != set()
        named, = wall()


def test_pieces_on_unlike_sheets_or_with_unlike_properties_are_not_joined():
    for what, names in ((what, names) for what in ("sheets", "metadata") for names in (("left", "right"), ("left", None))):
        model, _shared, _deck, _web, sketch, cut = authored(ACROSS)
        for key, name in zip(("face/0", "face/1"), names):
            if name is None:
                continue
            face, = now(model, cut, key)
            if what == "sheets":
                model.add_sheet((face,), name=name)
            else:
                model.set_face_metadata(face, {"thickness": name})
        before = content(model)
        report = redraw(model, sketch, EDGE)
        assert not report.success and "joins parts of the plate that are" in report.diagnostic
        after = content(model)
        assert {key for key in before if before[key] != after[key]} <= {"features", "revision"}


def second_cut(model, target, points):
    d = SketchDefinition({str(i): p for i, p in enumerate(points)}, tuple(map(str, range(len(points)))))
    sketch = model.features.append("geometry.sketch.plane", parameters=d.to_parameters() | {
        "plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}})
    keys = sketch_wire_edge_keys(d)[0]
    cut = model.features.append(
        "geometry.sketch.cut", parameters={"wire_sizes": [len(keys)], "wire_ids": [], "sketch_feature_id": sketch.feature_id},
        inputs={"target": (target,), "profile": tuple(FeatureOutputRef(sketch.feature_id, key, "edge") for key in keys)})
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    return sketch, cut


def test_a_feature_that_names_a_piece_by_its_number_is_not_lost():
    model, _face, sketch, cut = features(ACROSS)
    assert model.regenerate_features().success
    second_cut(model, EntityRef("face", now(model, cut, "face/1")[0]), ((7, 7), (8, 7), (8, 8), (7, 8)))
    report = redraw(model, sketch, moved(ACROSS, .1))
    assert not report.success and "bind the feature to the output of the cut" in report.diagnostic


@pytest.mark.parametrize("make", [features, authored])
@pytest.mark.parametrize("second", [((1, -1), (2, -1), (2, 11), (1, 11)), ((1, -1), (2, -1), (2, 2), (1, 2)),
                                    ((1, 2), (2, 2), (2, 3), (1, 3)), ((3, 3), (5, 3), (5, 5), (3, 5))],
                         ids=["across", "edge", "inside", "over the first"])
def test_two_openings_in_one_plate_can_both_be_moved(make, second):
    made = make(ACROSS)
    model, sketch, cut = made[0], made[-2], made[-1]
    assert model.regenerate_features().success
    other, _second = second_cut(model, FeatureOutputRef(cut.feature_id, "face/0", "face"), second)

    def left(first, then):
        return 100-Polygon(first).union(Polygon(then).intersection(box(0, 0, min(x for x, _y in first), 10))).intersection(PLATE).area
    now_first, now_second = ACROSS, second
    for sketched, points in ((sketch, moved(ACROSS, .3)), (other, moved(second, .2)), (sketch, ACROSS), (other, second)):
        report = redraw(model, sketched, points)
        assert report.success, report.diagnostic
        now_first, now_second = (points, now_second) if sketched is sketch else (now_first, points)
        assert not model.validate_topology()
        assert sum(area(model, face) for face in model.faces if make is features or face != now(model, made[3])[0]) == pytest.approx(
            left(now_first, now_second))
        reload(model)


def test_a_point_that_is_tied_to_the_cut_away_part_of_an_edge():
    from anygeometry.structural import AttachmentEvidence, AttachmentKind, AttachmentTargetKind, ParameterRange
    for at, refused in ((.5, True), (.1, False)):
        model, face = plate()
        edge = model.faces[face].loop[0].edge
        vertex = model.add_point(*model.sample_edge(edge, [at])[0])
        attachment = model.add_attachment(
            None, AttachmentKind.VERTEX_ON_EDGE, AttachmentTargetKind.EDGE, edge, ParameterRange.point(0),
            (ParameterRange.point(at),), source_kind="vertex", source_id=vertex, evidence=AttachmentEvidence.EXACT)
        outline = [draw(model, rectangle(4, -1, 6, 1))]
        before = content(model)
        if refused:
            with pytest.raises(GeometryError, match="that the opening takes away"):
                apply_sketch_cut(model, face, outline)
            assert content(model) == before
        else:
            apply_sketch_cut(model, face, outline)
            assert model.faces_using_edge(model.attachments[attachment].target_id)


def test_a_name_for_the_plate_holds_when_an_opening_goes_from_inside_to_across():
    model, _face, sketch, cut = features(INSIDE)
    assert model.regenerate_features().success
    whole = FeatureOutputRef(cut.feature_id, "face", "face")
    for points, count in ((ACROSS, 2), (EDGE, 1), (ACROSS, 2), (INSIDE, 1)):
        assert redraw(model, sketch, points).success
        assert len(model.features.resolve(whole, model)) == count


def four_corners(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def test_a_part_of_the_edge_that_goes_from_one_opening_to_the_next():
    """Review round 17, finding 1: the border between two notches that touch moves a little, and with it a piece of the edge."""
    model, (left, right, other) = box_cuts(((2, -1, 4, 2), (4, -1, 6, 3), (7, -1, 9, 1)))
    for x in (3, 5):
        model.tag(edge_there(model, (x, 0)), "watch")
    model = reload(model)
    for sketch, outline in ((left, four_corners(2, -1, 4.1, 2)), (right, four_corners(4.1, -1, 6, 3))):
        parameters = model.features.get(sketch.feature_id).parameters
        model.features.update(sketch.feature_id, parameters=dict(parameters) | {"points": {str(i): p for i, p in enumerate(outline)}})
    refused(model, other, four_corners(7, .5, 9, 1.5), "it is not certain")


@pytest.mark.parametrize("later", ["nothing", "hole in another plate"])
def test_a_hole_by_hand_in_a_copy_is_not_filled(later):
    """Review round 17, finding 2: whatever features come after the copy."""
    from anygeometry.operations import punch_hole
    model, sketch, copy = plates_with_a_copy("features", "copy")
    if later != "nothing":
        other, _points = far_plate(model)
        model.features.append("geometry.trim_hole", inputs={"face": (FeatureOutputRef(other.feature_id, "face", "face"),)},
                              parameters={"centre": [35, 5, 0], "radius": .5})
        assert model.regenerate_features().success
    face, = copied_faces(model, copy)
    punch_hole(model, face, (7, 57, 40), .5)
    refused(model, sketch, DEEPER, "without a feature")


@pytest.mark.parametrize("over", [False, True])
def test_a_cut_gets_another_sketch_and_the_old_one_is_deleted(over):
    """Review round 17, finding 3."""
    model, *_rest, base = authored(((8, 5), (9, 5), (9, 6), (8, 6)))
    old, cut = second_cut(model, FeatureOutputRef(base.feature_id, "face", "face"), four_corners(2, -1 if over else 2, 4, 3))
    points = {str(i): p for i, p in enumerate(four_corners(6, -1 if over else 2, 8, 3))}
    new = model.features.append(old.kind, parameters=dict(old.parameters) | {"points": points})
    model.features.move(new.feature_id, len(model.features.records)-2)
    record = model.features.get(cut.feature_id)
    model.features.update(cut.feature_id, inputs=dict(record.inputs) | {"profile": tuple(
        FeatureOutputRef(new.feature_id, ref.output_key, ref.kind) for ref in record.inputs["profile"])},
        parameters=dict(record.parameters) | {"sketch_feature_id": new.feature_id})
    model.features.remove(old.feature_id)
    model = reload(model)
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    piece, = now(model, cut)
    assert area(model, piece) == pytest.approx(100-1-(6 if over else 2))


def test_a_plate_with_stiffeners_that_are_attached_to_it():
    """The cut divides the attachments of the stiffeners that it crosses, which is no change by hand."""
    from anygeometry.structural import AttachmentKind, ParameterRange
    model, face = plate()
    for y in (.5, 5):
        v = model.add_points(((0, y, 0), (10, y, 0)))
        stiffener = model.add_member((model.add_line(*v),), name=f"stiffener {y}")
        model.add_attachment(stiffener, AttachmentKind.MEMBER_ON_FACE, "face", face, ParameterRange(0, 1),
                             (ParameterRange(0, 1), ParameterRange.point(y/10)))
    model.features.capture_baseline(model)
    sketch, _cut = second_cut(model, EntityRef("face", face), four_corners(2, -1, 4, 1))
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    assert redraw(model, sketch, four_corners(2, -1, 5, 2)).success
    assert sum(areas_of(model)) == pytest.approx(94)
    assert {item.member_id for item in model.attachments.values()} == set(model.members)


@pytest.mark.parametrize("copied", [False, True])
def test_a_corner_that_is_moved_by_hand_in_a_plate_beside_the_cut(copied):
    """The plate is made of that point, also when it is made again, and keeps the change; a copy of it would move too, and is refused."""
    model, sketch, copy = plates_with_a_copy("features", "copy", of="web")
    if not copied:
        model.features.remove(copy.feature_id)
        assert model.regenerate_features().success
    corner, = (point for point in model.vertices if np.allclose(model.vertex_position(point), (10, 0, -3)))
    model.move_point(corner, 10, 0, -4)
    if copied:
        refused(model, sketch, DEEPER, "without a feature")
        return
    model = reload(model)
    report = redraw(model, sketch, DEEPER)
    assert report.success, report.diagnostic
    assert np.allclose(model.vertex_position(corner), (10, 0, -4)) and any(
        corner in (model.edges[use.edge].start, model.edges[use.edge].end) for face in model.faces.values() for use in face.loop)


def test_only_a_model_with_a_cut_over_an_edge_remembers_what_the_features_have_made():
    from anygeometry._cut_lineage import BEFORE, SHAPES
    model, _face, sketch, cut = features(INSIDE)
    assert model.regenerate_features().success
    for outline, kept in ((EDGE, True), (ACROSS, True), (INSIDE, False)):
        model = reload(model)
        assert redraw(model, sketch, outline).success
        parameters = model.features.get(cut.feature_id).parameters
        assert (SHAPES in parameters) == kept and BEFORE not in parameters


def test_a_feature_is_deleted_and_the_opening_goes_over_the_edge_in_one_edit():
    """The features are run again as they were before both, and nothing was changed by hand."""
    from anygeometry.operations import punch_hole
    model, *_rest, base = authored(((8, 5), (9, 5), (9, 6), (8, 6)))
    sketch, cut = second_cut(model, FeatureOutputRef(base.feature_id, "face", "face"), INSIDE)
    other, _points = far_plate(model)
    assert model.regenerate_features().success
    for by_hand in (True, False):
        edited = reload(model)
        if by_hand:
            punch_hole(edited, now(edited, cut)[0], (1, 9, 0), .3)
        edited.features.remove(other.feature_id)
        edited.features.update(sketch.feature_id, parameters=dict(edited.features.get(sketch.feature_id).parameters) | {
            "points": {str(i): p for i, p in enumerate(EDGE)}})
        edited = reload(edited)
        report = edited.regenerate_features()
        assert report.success != by_hand and (not by_hand or "without a feature" in report.diagnostic), report.diagnostic


def test_a_copied_line_beside_a_copied_plate_that_was_moved_by_hand():
    """Review round 18, finding 1: a beam is on it."""
    model, (sketch,) = box_cuts(((2, -1, 4, 1),))
    cut = model.features.records[-1]
    points = [model.features.append("geometry.point", parameters={"position": [x, 5, 1]}) for x in (2, 8)]
    line = model.features.append("geometry.line", inputs={
        port: (FeatureOutputRef(point.feature_id, "point", "vertex"),) for port, point in zip(("start", "end"), points)})
    model.features.append("geometry.copy", inputs={"entities": (
        FeatureOutputRef(cut.feature_id, "face", "face"), FeatureOutputRef(line.feature_id, "edge", "edge"))},
        parameters={"matrix": [[1, 0, 0, 0], [0, 1, 0, 20], [0, 0, 1, 0], [0, 0, 0, 1]]})
    assert model.regenerate_features().success
    edge, = (edge for edge in model.edges.values() if all(
        tuple(model.vertex_position(vertex)[1:]) == (25, 1) for vertex in (edge.start, edge.end)))
    model.add_member((edge.id,), name="stiffener")
    assert redraw(reload(model), sketch, four_corners(2, -1, 4, 2)).success
    model.move_point(edge.end, 9, 25, 1)
    refused(model, sketch, four_corners(2, -1, 4, 2), "without a feature")


@pytest.mark.parametrize("also", ["edited sketch", "edited hole", "deleted line"])
def test_the_first_cut_comes_with_other_changes_in_one_update(also):
    """Review round 18, finding 2: nothing was changed by hand."""
    model, face = plate()
    model.features.capture_baseline(model)
    outline = SketchDefinition(dict(zip("0123", INSIDE)), tuple("0123"))
    at = model.features.append("geometry.sketch.plane", parameters=outline.to_parameters() | {
        "plane": {"origin": [0, 0, 0], "normal": [0, 0, 1], "x_axis": [1, 0, 0]}})
    hole = model.features.append("geometry.trim_hole", inputs={"face": (EntityRef("face", face),)}, parameters={"centre": [8, 8, 0], "radius": .5})
    loose = model.features.append("geometry.point", parameters={"position": [20, 20, 0]})
    assert model.regenerate_features().success
    if also == "edited sketch":
        model.features.update(at.feature_id, parameters=dict(model.features.get(at.feature_id).parameters) | {"points": dict(zip("0123", EDGE))})
    elif also == "edited hole":
        model.features.update(hole.feature_id, parameters={"centre": [8, 8, 0], "radius": 1.})
    else:
        model.features.remove(loose.feature_id)
    if also != "edited sketch":
        model.features.update(at.feature_id, parameters=dict(model.features.get(at.feature_id).parameters) | {"points": dict(zip("0123", EDGE))})
    model.features.append("geometry.sketch.cut", inputs={"target": (EntityRef("face", face),), "profile": tuple(
        FeatureOutputRef(at.feature_id, key, "edge") for key in sketch_wire_edge_keys(outline)[0])},
        parameters={"wire_sizes": [4], "wire_ids": [], "sketch_feature_id": at.feature_id})
    model = reload(model)
    report = model.regenerate_features()
    assert report.success, report.diagnostic


@pytest.mark.parametrize("by_hand", [None, "old source", "new source"])
def test_a_copy_gets_another_source(by_hand):
    """Review round 18, finding 3: a change by hand of the new source comes along, as it is there when the copy is made."""
    from anygeometry.operations import punch_hole
    model = GeometryModel()
    first, second, third = (model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)])) for dx in (0, 30, 60))
    model.features.capture_baseline(model)
    second_cut(model, EntityRef("face", first), EDGE)
    copy = model.features.append("geometry.copy", inputs={"entities": (EntityRef("face", second),)},
                                 parameters={"matrix": [[1, 0, 0, 0], [0, 1, 0, 20], [0, 0, 1, 0], [0, 0, 0, 1]]})
    assert model.regenerate_features().success
    if by_hand:
        punch_hole(model, second if by_hand == "old source" else third, (65 if by_hand == "new source" else 35, 5, 0), 1)
    model.features.update(copy.feature_id, inputs={"entities": (EntityRef("face", third),)})
    model = reload(model)
    report = model.regenerate_features()
    assert report.success, report.diagnostic
    hole = np.pi
    assert area(model, second) == pytest.approx(100-(hole if by_hand == "old source" else 0), rel=1e-6)
    assert area(model, third) == pytest.approx(100-(hole if by_hand == "new source" else 0), rel=1e-6)
    copied, = (face for face in model.faces if np.allclose(outline_middle(model, face)[:2], (65, 25)))
    assert area(model, copied) == pytest.approx(area(model, third))


def test_a_line_gets_another_point_and_the_old_point_is_deleted():
    model, sketch, copy = plates_with_a_copy("features", "copy", of="web")
    model.features.remove(copy.feature_id)
    assert model.regenerate_features().success
    old = next(record for record in model.features.records if record.kind == "geometry.point" and tuple(record.parameters["position"]) == (10, 0, -3))
    new = model.features.append("geometry.point", parameters={"position": [11, 0, -3]})
    model.features.move(new.feature_id, 0)
    for record in list(model.features.records):
        if record.kind == "geometry.line":
            inputs = {port: tuple(FeatureOutputRef(new.feature_id, ref.output_key, ref.kind) if getattr(ref, "feature_id", None) == old.feature_id else ref
                                  for ref in refs) for port, refs in record.inputs.items()}
            if inputs != dict(record.inputs):
                model.features.update(record.feature_id, inputs=inputs)
    model.features.remove(old.feature_id)
    model = reload(model)
    report = redraw(model, sketch, DEEPER)
    assert report.success, report.diagnostic
    assert any(np.allclose(model.vertex_position(vertex), (11, 0, -3)) for vertex in model.vertices)


@pytest.mark.parametrize("what", ["tag", "group", "beam"])
def test_what_is_on_a_copy_that_gets_another_source_is_not_lost_without_a_message(what):
    """Review round 19, finding 1."""
    model, sketch, copy = plates_with_a_copy("features", "copy")
    other = EntityRef("face", model.add_plate(model.add_points([(x+30, y, 0) for x, y in four_corners(0, 0, 10, 10)])))
    side, = (EntityRef("edge", edge) for edge in model.edges if np.allclose(model.sample_edge(edge, [.5])[0], (3, 51, 40)))
    attach(model, what, side)
    model = reload(model)
    model.features.update(copy.feature_id, inputs={"entities": (other,)})
    refused(model, sketch, DEEPER, "it is not certain", "lacks one exact replacement role")


def test_a_transform_is_edited_and_the_first_opening_added_in_one_update():
    """Review round 19, finding 2: a copy names the moved plate by its number."""
    def shift(y):
        return {"matrix": [[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]}
    model = GeometryModel()
    target, source = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (0, 30))
    model.features.capture_baseline(model)
    transform = model.features.append("geometry.transform", parameters=shift(1), inputs={"entities": (source,)})
    copy = model.features.append("geometry.copy", parameters=shift(20), inputs={"entities": (source,)})
    model.features.append("geometry.copy", parameters=shift(20), inputs={"entities": (FeatureOutputRef(copy.feature_id, f"face/{source.id}", "face"),)})
    assert model.regenerate_features().success
    model.features.update(transform.feature_id, parameters=shift(2))
    second_cut(model, target, EDGE)                                 # makes the model again
    assert sorted(round(outline_middle(model, face)[1], 6) for face in model.faces if model.vertex_position(
        model.edges[model.faces[face].loop[0].edge].start)[0] > 20) == [7, 27, 47]


@pytest.mark.parametrize("change", ["another plate too", "copy one plate less", "beside a plate of no feature", "copy another plate too"])
def test_an_edited_feature_takes_another_plate_with_the_first_opening_in_one_update(change):
    """Review round 20, finding 2: what the features have made and what nobody has made is then divided in another way than before."""
    def shift(y):
        return {"matrix": [[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]}
    results = []
    for separate in (True, False):
        model = GeometryModel()
        first, second, deck = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (30, 60, 0))
        corners = [model.edges[use.edge] for use in model.faces[first.id].loop]
        side = next(edge for edge in corners if all(model.vertex_position(v)[1] == 0 for v in (edge.start, edge.end)))
        model.add_plate((side.end, side.start, *model.add_points([(30, 0, -3), (40, 0, -3)])))
        model.features.capture_baseline(model)
        both = change == "copy one plate less"
        kind = "geometry.copy" if change.startswith("copy") else "geometry.transform"
        feature = model.features.append(kind, parameters=shift(.5), inputs={"entities": (first, second) if both else (first,)})
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        if change == "beside a plate of no feature":
            model.features.update(feature.feature_id, parameters=shift(1))
        else:
            model.features.update(feature.feature_id, inputs={"entities": (first,) if both else (first, deck)})
        if separate:
            assert model.regenerate_features().success
        second_cut(model, deck, EDGE)                               # makes the model again
        results.append(sorted((round(area(model, face), 6), *(round(float(x), 6) for x in outline_middle(model, face))) for face in model.faces))
    assert results[0] == results[1]


@pytest.mark.parametrize("by_hand", ["a plate is moved", "a plate is added"])
def test_a_change_by_hand_is_found_beside_an_edited_feature(by_hand):
    """As before round 20: only what the edited feature has to do with is not looked at."""
    model = GeometryModel()
    first, deck, other = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (30, 0, 60))
    model.features.capture_baseline(model)
    shift = [[[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]] for y in (1, 2)]
    feature = model.features.append("geometry.transform", parameters={"matrix": shift[0]}, inputs={"entities": (first,)})
    assert model.regenerate_features().success
    if by_hand == "a plate is moved":
        model.move_point(model.edges[model.faces[other.id].loop[0].edge].start, 59, -1, 0)
    else:
        model.add_plate(model.add_points([(x+90, y, 0) for x, y in four_corners(0, 0, 10, 10)]))
    model.features.update(feature.feature_id, parameters={"matrix": shift[1]})
    with pytest.raises(AssertionError, match="without a feature"):
        second_cut(model, deck, EDGE)


@pytest.mark.parametrize("between", ["one update", "update between", "copy of the model"])
@pytest.mark.parametrize("deleted", ["copy", "opening"])
def test_the_only_feature_is_deleted_before_the_first_opening_over_an_edge(deleted, between):
    """Found with random updates: what it had made stays until the next replay, and was not changed by hand."""
    model = GeometryModel()
    deck, other = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (0, 30))
    model.features.capture_baseline(model)
    if deleted == "copy":
        feature = model.features.append("geometry.copy", inputs={"entities": (other,)}, parameters={
            "matrix": [[1, 0, 0, 0], [0, 1, 0, 20], [0, 0, 1, 0], [0, 0, 0, 1]]})
        assert model.regenerate_features().success
        model.features.remove(feature.feature_id)
    else:
        sketch, cut = second_cut(model, deck, four_corners(6, 6, 7, 7))
        model.features.remove(cut.feature_id)
        model.features.remove(sketch.feature_id)
    if between != "one update":
        assert model.regenerate_features().success
    if between == "copy of the model":
        model = model.clone()
    second_cut(model, deck, EDGE)
    assert len(model.faces) == 2


def test_a_plate_added_by_hand_is_not_lost_when_the_only_feature_is_deleted():
    model = GeometryModel()
    deck, other = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (0, 30))
    model.features.capture_baseline(model)
    feature = model.features.append("geometry.copy", inputs={"entities": (other,)}, parameters={
        "matrix": [[1, 0, 0, 0], [0, 1, 0, 20], [0, 0, 1, 0], [0, 0, 0, 1]]})
    assert model.regenerate_features().success
    model.add_plate(model.add_points([(x+90, y, 0) for x, y in four_corners(0, 0, 10, 10)]))
    model.features.remove(feature.feature_id)
    with pytest.raises(AssertionError, match="without a feature"):
        second_cut(model, deck, EDGE)


def test_what_made_the_model_is_remembered_only_until_the_next_replay_and_never_saved():
    model = GeometryModel()
    deck = EntityRef("face", model.add_plate(model.add_points([(x, y, 0) for x, y in four_corners(0, 0, 10, 10)])))
    model.features.capture_baseline(model)
    sketch, cut = second_cut(model, deck, INSIDE)
    before = model.design_snapshot()
    revision = model.revision
    model.features.update(sketch.feature_id, parameters=dict(model.features.get(sketch.feature_id).parameters))
    assert model.revision == revision and "was" not in before["features"] and "was" not in model.design_snapshot()["features"]
    saved = to_dict(model)
    model.features.remove(cut.feature_id)
    model.features.remove(sketch.feature_id)
    assert model.regenerate_features().success
    after = model.design_snapshot()
    assert [record.kind for record in after["features"]["was"]] == ["geometry.sketch.plane", "geometry.sketch.cut"]
    assert to_dict(model)["features"].keys() == saved["features"].keys()
    model.restore_design(before)
    assert "was" not in model.design_snapshot()["features"]
    model.restore_design(after)
    second_cut(model, deck, EDGE)
    assert "was" not in model.design_snapshot()["features"] and len(model.faces) == 1


def test_a_stiffened_plate_is_added_to_a_transform_with_the_first_opening_in_one_update():
    """Review round 21, finding 1: the stiffener goes along with its plate."""
    from anygeometry.structural import AttachmentKind, ParameterRange
    model = GeometryModel()
    first, deck = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (30, 0))
    points = model.add_points(((0, 5, 0), (10, 5, 0)))
    beam = model.add_member((model.add_line(*points),), name="stiffener")
    model.add_attachment(beam, AttachmentKind.MEMBER_ON_FACE, "face", deck.id, ParameterRange(0, 1), (ParameterRange(0, 1), ParameterRange.point(.5)))
    model.features.capture_baseline(model)
    move = model.features.append("geometry.transform", inputs={"entities": (first,)}, parameters={
        "matrix": [[1, 0, 0, 0], [0, 1, 0, .5], [0, 0, 1, 0], [0, 0, 0, 1]]})
    assert model.regenerate_features().success
    model.features.update(move.feature_id, inputs={"entities": (first, deck)})
    second_cut(model, deck, EDGE)
    assert model.vertex_position(points[0])[1] == 5.5 and len(model.attachments) == 1


@pytest.mark.parametrize("drawn_first", [True, False])
def test_an_opening_on_what_a_deleted_feature_has_left_is_drawn_over_the_edge_later(drawn_first):
    """Review round 21, finding 2."""
    model = GeometryModel()
    deck = EntityRef("face", model.add_plate(model.add_points([(x, y, 0) for x, y in four_corners(0, 0, 10, 10)])))
    model.features.capture_baseline(model)
    move = model.features.append("geometry.transform", inputs={"entities": (deck,)}, parameters={
        "matrix": [[1, 0, 0, 0], [0, 1, 0, .5], [0, 0, 1, 0], [0, 0, 0, 1]]})
    assert model.regenerate_features().success
    model.features.remove(move.feature_id)
    assert model.regenerate_features().success
    if drawn_first:
        drawing = SketchDefinition(dict(zip("0123", INSIDE)), tuple("0123"))
        sketch = model.features.append("geometry.sketch.plane", parameters=drawing.to_parameters() | FLAT)
        assert model.regenerate_features().success
        model.features.append("geometry.sketch.cut", inputs={"target": (deck,), "profile": tuple(
            FeatureOutputRef(sketch.feature_id, key, "edge") for key in sketch_wire_edge_keys(drawing)[0])},
            parameters={"wire_sizes": [4], "wire_ids": [], "sketch_feature_id": sketch.feature_id})
        assert model.regenerate_features().success
    else:
        sketch, _cut = second_cut(model, deck, INSIDE)
    report = redraw(model, sketch, EDGE)
    assert report.success, report.diagnostic
    assert areas_of(model) == [98]


def test_an_opening_is_edited_and_deleted_without_an_update_between():
    model = GeometryModel()
    deck = EntityRef("face", model.add_plate(model.add_points([(x, y, 0) for x, y in four_corners(0, 0, 10, 10)])))
    model.features.capture_baseline(model)
    sketch, cut = second_cut(model, deck, INSIDE)
    model.features.update(sketch.feature_id, parameters=dict(sketch.parameters) | {"points": dict(zip("0123", four_corners(6, 6, 7, 7)))})
    model.features.remove(cut.feature_id)
    model.features.remove(sketch.feature_id)
    assert model.regenerate_features().success
    second_cut(model, deck, EDGE)


def test_a_change_by_hand_is_found_also_in_what_is_edited_with_the_first_opening():
    model = GeometryModel()
    first, deck = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (30, 0))
    model.features.capture_baseline(model)
    shift = [[[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]] for y in (1, 2)]
    move = model.features.append("geometry.transform", inputs={"entities": (first,)}, parameters={"matrix": shift[0]})
    assert model.regenerate_features().success
    model.move_point(model.edges[model.faces[first.id].loop[0].edge].start, 29, -1, 0)
    model.features.update(move.feature_id, parameters={"matrix": shift[1]})
    with pytest.raises(AssertionError, match="without a feature"):
        second_cut(model, deck, EDGE)


def test_an_opening_deleted_long_ago_does_not_count():
    """The only opening is deleted, another one is drawn inside, and then one over the edge; the plate has kept its number."""
    model = GeometryModel()
    deck = EntityRef("face", model.add_plate(model.add_points([(x, y, 0) for x, y in four_corners(0, 0, 10, 10)])))
    model.features.capture_baseline(model)
    sketch, cut = second_cut(model, deck, INSIDE)
    model.features.remove(cut.feature_id)
    model.features.remove(sketch.feature_id)
    assert model.regenerate_features().success
    second_cut(model, deck, four_corners(6, 6, 7, 7))
    face, = model.faces
    second_cut(model, EntityRef("face", face), EDGE)
    assert len(model.faces) == 1


def test_another_feature_comes_between_the_deletion_and_the_opening():
    model = GeometryModel()
    deck, other = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (0, 30))
    model.features.capture_baseline(model)
    shift = {"matrix": [[1, 0, 0, 0], [0, 1, 0, 20], [0, 0, 1, 0], [0, 0, 0, 1]]}
    copy = model.features.append("geometry.copy", inputs={"entities": (other,)}, parameters=shift)
    assert model.regenerate_features().success
    model.features.remove(copy.feature_id)
    assert model.regenerate_features().success
    model.features.append("geometry.copy", inputs={"entities": (deck,)}, parameters=shift)
    assert model.regenerate_features().success
    second_cut(model, deck, EDGE)
    assert len(model.faces) == 4                                    # the deleted copy too, as it is without an opening over an edge


@pytest.mark.parametrize("when", ["before the first opening over the edge", "after it", "after it, and another edit between"])
def test_a_plate_that_a_feature_made_and_that_was_deleted_by_hand_does_not_come_back(when):
    """Review round 22, finding 1."""
    model = GeometryModel()
    corners = model.add_points([(x, y, 0) for x, y in four_corners(0, 0, 10, 10)])
    far = model.add_points([(x, y, 0) for x, y in four_corners(30, 0, 40, 10)])
    rim = tuple(EntityRef("edge", model.add_line(far[i-1], far[i])) for i in range(4))
    model.features.capture_baseline(model)
    lines = [model.features.append("geometry.line", inputs={"start": (EntityRef("vertex", a),), "end": (EntityRef("vertex", b),)})
             for a, b in zip(corners, (*corners[1:], corners[0]))]
    other = model.features.append("geometry.face", inputs={"edges": rim})
    deck = model.features.append("geometry.face", inputs={"edges": tuple(FeatureOutputRef(line.feature_id, "edge", "edge") for line in lines)})
    sketch, _cut = second_cut(model, FeatureOutputRef(deck.feature_id, "face", "face"), INSIDE if when.startswith("before") else EDGE)
    old = model.features.get(other.feature_id).outputs["face"]
    model.remove_face(old.id)
    if when.endswith("between"):
        far_plate(model)                                            # does not make the plate again
    if when.startswith("before"):                                   # begins with the sketch, and does not make the plate again
        assert redraw(model, sketch, EDGE).success and areas_of(model) == [98]
    areas = areas_of(model)                                         # (to_dict refuses such a model, as without an opening over an edge)
    report = redraw(model, sketch, DEEPER)
    assert not report.success and "without a feature (it was deleted)" in report.diagnostic
    assert areas_of(model) == areas and old.id not in model.faces


def test_a_plate_is_moved_and_divided_and_both_features_deleted_before_the_first_opening():
    """Review round 22, finding 2."""
    model = GeometryModel()
    deck, other = (EntityRef("face", model.add_plate(model.add_points([(x+dx, y, 0) for x, y in four_corners(0, 0, 10, 10)]))) for dx in (0, 30))
    model.features.capture_baseline(model)
    shift = {"matrix": [[1, 0, 0, 0], [0, 1, 0, .5], [0, 0, 1, 0], [0, 0, 0, 1]]}
    move = model.features.append("geometry.transform", inputs={"entities": (other,)}, parameters=shift)
    split = model.features.append("geometry.split_face", inputs={"face": (other,)})
    assert model.regenerate_features().success
    model.features.remove(split.feature_id)
    model.features.remove(move.feature_id)
    assert model.regenerate_features().success
    model.features.append("geometry.transform", inputs={"entities": (deck,)}, parameters=shift)
    second_cut(model, deck, EDGE)
    assert areas_of(model) == [99, 100]


@pytest.mark.parametrize("shape", ["generator.cylinder", "generator.cone", "geometry.revolve"])
@pytest.mark.parametrize("first", [INSIDE, EDGE], ids=["inside first", "over the edge first"])
def test_saving_and_loading_is_no_change_by_hand(shape, first):
    """Review round 23: loading sets the direction of a slanted cylinder to the last digit again."""
    for axis in ([1, 0, 1], [1, 2, 3], [.3, -.7, .2], [-3, 1, .1]):
        model, *_rest, sketch, _cut = authored(first)
        if shape == "geometry.revolve":
            ends = [model.features.append("geometry.point", parameters={"position": position}) for position in ([33, 1, 0], [34, 2, 5])]
            line = model.features.append("geometry.line", inputs={port: (FeatureOutputRef(end.feature_id, "point", "vertex"),)
                                                                  for port, end in zip(("start", "end"), ends)})
            made = model.features.append(shape, inputs={"edges": (FeatureOutputRef(line.feature_id, "edge", "edge"),)}, parameters={
                "axis_point": [30, 0, 0], "axis_direction": axis, "angle": 1.})
        else:
            radius = {"radius": 2} if shape == "generator.cylinder" else {"radius_start": 2, "radius_end": 1}
            made = model.features.append(shape, parameters=radius | {"height": 4, "origin": [30, 0, 0], "axis": axis})
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        faces = [FeatureOutputRef(made.feature_id, key, "face") for key, ref in model.features.get(made.feature_id).outputs.items() if ref.kind == "face"]
        assert faces
        angle = np.cos(.7), np.sin(.7)
        model.features.append("geometry.copy", inputs={"entities": tuple(faces)}, parameters={
            "matrix": [[angle[0], -angle[1], 0, 100], [angle[1], angle[0], 0, 7], [0, 0, 1, .3], [0, 0, 0, 1]]})
        report = model.regenerate_features()
        assert report.success, report.diagnostic
        for points in (EDGE, DEEPER, EDGE):
            for _ in range(2):                                      # (not ``reload``: the last digit of a direction changes)
                model = from_dict(json.loads(json.dumps(to_dict(model))))
            report = redraw(model, sketch, points)
            assert report.success, report.diagnostic


def test_a_small_change_by_hand_is_found_after_saving_and_loading():
    model, *_rest, sketch, _cut = authored(EDGE)
    other = far_plate(model)[0]
    face = model.features.get(other.feature_id).outputs["face"].id
    corner = model.edges[model.faces[face].loop[0].edge].start
    x, y, z = model.vertex_position(corner)
    model.move_point(corner, x+1e-6, y, z)
    refused(model, sketch, DEEPER, "without a feature")
