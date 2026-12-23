"""A rolled-back transaction gives back the model's own records, not copies of them.

A deep copy of a record has arrays that can be written: the point or surface could then be moved in place, with
no new revision and no call of a change hook.
"""

import numpy as np
import pytest

from anygeometry import Arc, GeometryError, GeometryModel
from anygeometry.surfaces import CoonsSurface, Plane, RuledSurface

LINE = np.linspace(0.0, 1.0, 5)
ZERO, ONE = 0.0 * LINE, 0.0 * LINE + 1.0
SURFACES = {
    "plane": lambda: Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)),
    "ruled": lambda: RuledSurface(np.c_[LINE, ZERO, ZERO], np.c_[LINE, ONE, ZERO]),
    "coons": lambda: CoonsSurface(np.c_[LINE, ZERO, ZERO], np.c_[ONE, LINE, ZERO],
                                  np.c_[LINE, ONE, ZERO], np.c_[ZERO, LINE, ZERO]),
}


class Undo(Exception):
    pass


def undone(model, edit):
    with pytest.raises(Undo):
        with model.transaction():
            edit()
            raise Undo


def arrays(value):
    """Every array inside a record."""
    if isinstance(value, np.ndarray):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from arrays(item)
    else:
        names = getattr(type(value), "__dataclass_fields__", {})
        for name in names:
            yield from arrays(getattr(value, name))


def plate():
    model = GeometryModel()
    points = model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    return model, points, model.add_plate(points)


def test_a_point_cannot_be_written_after_a_rollback():
    model, points, _face = plate()
    vertex = model.vertices[points[0]]
    undone(model, lambda: model.move_point(points[0], 0.0, 0.0, 1.0))
    after = model.vertices[points[0]]
    with pytest.raises(ValueError, match="read-only"):
        after.position[0] = 5.0
    assert after is vertex
    assert tuple(after.position) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("name", SURFACES)
@pytest.mark.parametrize("support", ["surface", "parameterization"])
def test_the_surface_of_a_face_cannot_be_written_after_a_rollback(name, support):
    model, _points, face = plate()
    getattr(model, f"set_face_{support}")(face, SURFACES[name]())
    before = model.faces[face]
    undone(model, lambda: model.set_face_metadata(face, {"undone": True}))
    after = model.faces[face]
    found = list(arrays(getattr(after, support)))
    assert found and not any(item.flags.writeable for item in found)
    assert after is before
    assert dict(after.metadata) == {}


def test_deleted_records_come_back_as_they_were():
    model, points, face = plate()
    via = model.add_point(0.5, 0.5, 1.0)
    arc = model.add_arc(points[0], via, points[2])
    spline = model.add_spline(points[0], [via], points[2])
    edges = {number: model.edges[number] for number in (arc, spline)}
    record, revision = model.faces[face], model.revision

    def delete():
        model.remove_face(face)
        model.remove_edge(arc)
        model.remove_edge(spline)

    undone(model, delete)
    assert model.faces[face] is record
    assert all(model.edges[number] is edge for number, edge in edges.items())
    assert isinstance(model.edges[arc].curve, Arc)
    assert model.revision == revision


def test_a_refused_edit_gives_the_same_records_back():
    """The transaction that every public edit opens for itself."""
    model, points, _face = plate()
    vertices = dict(model.vertices)
    with pytest.raises(GeometryError):
        model.move_point(points[0], 1.0, 0.0, 0.0)   # on the next corner: the face would collapse
    assert all(model.vertices[number] is vertex for number, vertex in vertices.items())
    assert not any(vertex.position.flags.writeable for vertex in model.vertices.values())


def test_two_edits_of_one_record_give_the_first_back():
    model, points, _face = plate()
    vertex = model.vertices[points[0]]

    def edits():
        model.move_point(points[0], 0.0, 0.0, 1.0)
        with model.transaction():
            model.move_point(points[0], 0.0, 0.0, 2.0)

    undone(model, edits)
    assert model.vertices[points[0]] is vertex
