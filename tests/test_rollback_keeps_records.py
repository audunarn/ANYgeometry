"""An undone transaction, a restored snapshot and a copy leave no point or surface that can be written in place.

A deep copy of a record has arrays that can be written: the point or surface could then be moved with no new
revision and no call of a change hook.
"""

from dataclasses import dataclass, field
from functools import cached_property
from typing import get_args

import numpy as np
import pytest

from anygeometry import (
    Arc, EntityRef, GeometryError, GeometryModel, apply_intersections, plan_intersections, to_dict,
)
from anygeometry.editing import (
    circular_pattern, copy_entities, copy_translated, insert_model, linear_pattern, mirror_entities, rectangular_pattern,
)
from anygeometry.extrusions import BezierDirectrix, EllipseDirectrix
from anygeometry.surfaces import (
    Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface, Surface, _surface_copy,
)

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

    before = to_dict(model)
    undone(model, delete)
    assert to_dict(model) == before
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
    assert tuple(vertex.position) == (0.0, 0.0, 0.0)


# The curved ones do not fit the flat plate above; they go through the copy itself or a generated model.
CURVED = {
    "cylinder": lambda: Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0),
    "cone": lambda: Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0, 2.0),
    "extruded Bezier": lambda: ExtrudedSurface(BezierDirectrix(((0, 0, 0), (1, 1, 0), (2, 0, 0))), (0, 0, 1)),
    "extruded ellipse": lambda: ExtrudedSurface(EllipseDirectrix((0, 0, 0), (1, 0, 0), (0, 1, 0)), (0, 0, 1)),
}


def protection(value, path=""):
    """Which arrays of a surface can be written, the derived and the cached ones included."""
    found = {}
    for name in dir(type(value)):
        if isinstance(getattr(type(value), name), cached_property):
            getattr(value, name)   # it is in ``__dict__`` from now on
    for name in {*getattr(value, "__dict__", ()), *getattr(type(value), "__dataclass_fields__", ())}:
        item = getattr(value, name)
        if isinstance(item, np.ndarray):
            found[path + name] = item.flags.writeable
        elif hasattr(type(item), "__dataclass_fields__"):
            found.update(protection(item, f"{path}{name}."))
    return found


def test_the_copy_of_every_surface_type_is_protected_like_the_surface():
    made = [build() for build in (SURFACES | CURVED).values()]
    assert {type(surface) for surface in made} == set(get_args(Surface))
    for surface in made:
        surface.local_uv(surface.evaluate(0.3, 0.7))   # fills what an evaluation caches
        expected = protection(surface)
        copy = _surface_copy(surface)
        assert expected and protection(copy) == expected
        assert protection(_surface_copy(copy)) == expected
        assert np.array_equal(copy.evaluate(0.3, 0.7), surface.evaluate(0.3, 0.7))
        for name in getattr(surface, "__dict__", ()):
            if isinstance(getattr(surface, name), np.ndarray):
                assert not np.shares_memory(getattr(copy, name), getattr(surface, name))


def test_a_cached_value_is_not_copied():
    """A cached normal belongs to the plane that worked it out; the copy works out its own."""
    plane = SURFACES["plane"]()
    normal = plane.normal
    copy = _surface_copy(plane)
    assert "normal" not in vars(copy) and "normal" in vars(plane)
    assert np.array_equal(copy.normal, normal) and not copy.normal.flags.writeable


@dataclass(frozen=True)
class OwnSurface:
    """A surface type of the caller, with an array and a cached value that the caller writes."""

    scratch: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @cached_property
    def notes(self):
        return {}

    @property
    def directrix(self):
        raise RuntimeError("not for the kernel to read")


def test_a_surface_type_of_the_caller_is_copied_as_it_is():
    surface = OwnSurface()
    surface.notes["fitted"] = 42
    copy = _surface_copy(surface)
    assert copy.notes == {"fitted": 42} and copy.notes is not surface.notes
    assert copy.scratch.flags.writeable and copy.scratch is not surface.scratch


RESTORE = {"topology": ("topology_snapshot", "restore_topology"), "design": ("design_snapshot", "restore_design")}


@pytest.mark.parametrize("route", RESTORE)
@pytest.mark.parametrize("name", SURFACES)
def test_a_restored_face_cannot_be_written(name, route):
    model, points, face = plate()
    model.set_face_surface(face, SURFACES[name]())
    model.set_face_parameterization(face, SURFACES[name]())
    expected = protection(model.faces[face].surface)
    take, restore = (getattr(model, method) for method in RESTORE[route])
    snapshot = take()
    model.move_point(points[0], -1.0, 0.0, 0.0)
    restore(snapshot)
    record = model.faces[face]
    assert expected and not any(expected.values())
    assert protection(record.surface) == protection(record.parameterization) == expected
    assert tuple(model.vertices[points[0]].position) == (0.0, 0.0, 0.0)
    assert not any(vertex.position.flags.writeable for vertex in model.vertices.values())


def test_the_faces_of_a_clone_cannot_be_written():
    model, _points, face = plate()
    model.set_face_surface(face, SURFACES["plane"]())
    protection(model.faces[face].surface)
    copy = model.clone()
    assert protection(copy.faces[face].surface) == protection(model.faces[face].surface)
    assert not np.shares_memory(copy.faces[face].surface.origin, model.faces[face].surface.origin)


def test_a_restored_model_does_not_share_the_surfaces_of_its_snapshot():
    """The snapshot belongs to the caller; a change of it does not reach the model."""
    model, points, face = plate()
    model.set_face_surface(face, SURFACES["plane"]())
    snapshot = model.topology_snapshot()
    model.move_point(points[0], -1.0, 0.0, 0.0)
    model.restore_topology(snapshot)
    snapshot["face_state"][face][4].origin[2] = 7.0
    assert tuple(model.faces[face].surface.origin) == (0.0, 0.0, 0.0)


def generated():
    model = GeometryModel()
    model.features.capture_baseline(model)
    feature = model.features.append("generator.cylinder", parameters={
        "radius": 1.0, "height": 2.0, "circumferential_segments": 8})
    assert model.regenerate_features().success
    return model, feature


def cylinders_are_protected(model):
    found = [face.surface for face in model.faces.values() if isinstance(face.surface, Cylinder)]
    assert found and all(protection(surface) == protection(CURVED["cylinder"]()) for surface in found)


def test_the_faces_of_a_replayed_feature_cannot_be_written():
    model, feature = generated()
    cylinders_are_protected(model)
    model.features.update(feature.feature_id, parameters={
        "radius": 2.0, "height": 2.0, "circumferential_segments": 8})
    assert model.regenerate_features().success
    assert {surface.radius for face in model.faces.values()
            if isinstance(surface := face.surface, Cylinder)} == {2.0}
    cylinders_are_protected(model)


def test_the_faces_after_an_undone_feature_cannot_be_written():
    """Undo as an application does it: the design from before is restored."""
    model, feature = generated()
    before = model.design_snapshot()
    model.features.update(feature.feature_id, parameters={
        "radius": 2.0, "height": 2.0, "circumferential_segments": 8})
    assert model.regenerate_features().success
    model.restore_design(before)
    assert {surface.radius for face in model.faces.values()
            if isinstance(surface := face.surface, Cylinder)} == {1.0}
    cylinders_are_protected(model)


COPIES = {
    "copy in place": lambda model, refs: copy_entities(model, refs),
    "copy": lambda model, refs: copy_translated(model, refs, (0, 0, 5)),
    "insert": lambda model, _refs: insert_model(model, model.clone()),
    "mirror": lambda model, refs: mirror_entities(model, refs, (0, 0, 5), (0, 0, 1)),
    "linear pattern": lambda model, refs: linear_pattern(model, refs, (0, 0, 1), 5.0, 3),
    "circular pattern": lambda model, refs: circular_pattern(model, refs, (5, 0, 0), (0, 1, 0), 0.5, 3),
    "rectangular pattern": lambda model, refs: rectangular_pattern(
        model, refs, ((1, 0, 0), (0, 0, 1)), (5.0, 5.0), (2, 2)),
}


@pytest.mark.parametrize("name", COPIES)
def test_the_faces_of_a_copy_cannot_be_written(name):
    model, _points, face = plate()
    model.set_face_surface(face, SURFACES["plane"]())
    model.set_face_parameterization(face, SURFACES["ruled"]())
    protection(model.faces[face].surface)   # reads the normal, which a copy then took over
    COPIES[name](model, [EntityRef("face", face)])
    assert len(model.faces) > 1
    for record in model.faces.values():
        for surface in (record.surface, record.parameterization):
            assert surface is not None and not any(protection(surface).values())
    for number, record in model.faces.items():
        if number != face:
            assert not np.shares_memory(record.surface.origin, model.faces[face].surface.origin)


def test_the_faces_after_an_intersection_cannot_be_written():
    """``apply_intersections`` publishes its result as a restored snapshot."""
    model = GeometryModel()
    for corners in (((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)), ((1, -1, -1), (1, 2, -1), (1, 2, 1), (1, -1, 1))):
        model.add_plate(model.add_points(corners))
    for face in model.faces.values():
        protection(face.surface)
    before = len(model.faces)
    apply_intersections(model, plan_intersections(model, tuple(model.faces), policy="connect"), policy="connect")
    assert len(model.faces) > before
    for face in model.faces.values():
        assert isinstance(face.surface, Plane) and not any(protection(face.surface).values())


DIRECTRICES = {
    "Bezier": lambda: BezierDirectrix(((0, 0, 0), (1, 1, 0), (2, 0, 0))),
    "Bezier, normal turned": lambda: BezierDirectrix(((0, 0, 0), (1, 0, -1), (2, 0, 0))),
    "ellipse": lambda: EllipseDirectrix((1, 2, 3), (1, 0, 0), (0, 2, 0), 0.5, 1.0),
}


@pytest.mark.parametrize("name", DIRECTRICES)
def test_the_profile_plane_of_an_extruded_surface_cannot_be_written(name):
    """In a new model as well: ``origin`` and ``normal`` set the extrusion coordinate of every point."""
    directrix = DIRECTRICES[name]()
    moved = directrix.transformed(np.eye(4))
    surface = ExtrudedSurface(directrix, (1, 1, 1))
    for owner in (directrix, moved, _surface_copy(surface).directrix):
        for array in (owner.origin, owner.normal):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 5.0
    copy = _surface_copy(surface)
    for array in (surface.profile_origin, surface.profile_normal, copy.profile_origin, copy.profile_normal):
        assert not array.flags.writeable


@dataclass(frozen=True)
class OwnExtrusion(ExtrudedSurface):
    """A caller's subclass with an array of its own under a name that a directrix uses as well."""

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "origin", np.zeros(3))


def test_only_a_directrix_has_its_origin_protected_by_a_copy():
    surface = OwnExtrusion(DIRECTRICES["ellipse"](), (1, 1, 1))
    copy = _surface_copy(surface)
    assert surface.origin.flags.writeable and copy.origin.flags.writeable
    assert not copy.directrix.origin.flags.writeable


@pytest.mark.parametrize("name", DIRECTRICES)
def test_an_extruded_face_stays_protected_when_undone_restored_cloned_and_inserted(name):
    """An extruded face in a model: undone, restored, cloned and inserted."""
    model, _points, face = plate()
    model.set_face_parameterization(face, ExtrudedSurface(DIRECTRICES[name](), (1, 1, 1)))
    expected = protection(model.faces[face].parameterization)
    assert expected["directrix.origin"] is expected["directrix.normal"] is False
    undone(model, lambda: model.set_face_metadata(face, {"undone": True}))
    assert protection(model.faces[face].parameterization) == expected
    copies = [model.clone(), GeometryModel()]
    insert_model(copies[1], model)
    snapshot = model.topology_snapshot()
    model.set_face_metadata(face, {"later": True})
    model.restore_topology(snapshot)
    for item in (model, *copies):
        (record,) = item.faces.values()
        assert protection(record.parameterization) == expected
