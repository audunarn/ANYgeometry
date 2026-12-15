"""R4 final fix G1: with both R4 contexts off, projection and UV membership
on cylinder faces, and bounded line/cylinder admission of duck-typed
cylinders, keep main's results (owner decision 111; findings A1-A3, A6, D5-D7).
"""

import contextlib
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryModel, from_dict, to_dict
from anygeometry.entities import OrientedEdge
from anygeometry.predicates import IntersectionKind, qualified_line_cylinder
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import experimental_trim_membership


def _quarter_unit():
    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, math.pi / 2)
    point = model.add_point
    low, high = [[point(*support.evaluate(u, v)) for u in (0, .5, 1)] for v in (0, 1)]
    face = model.add_face(
        [model.add_arc(*low), model.add_line(low[2], high[2]),
         model.add_arc(*high[::-1]), model.add_line(high[0], low[0])],
        (0, 1, 2, 3), surface=support)
    return model, face, support


def _quarter_radius5():
    model = GeometryModel()
    a, b, c, d, e, f = model.add_points([(x, y, z) for z in (0, 2) for x, y in ((5, 0), (4, 3), (0, 5))])
    loop = tuple(OrientedEdge(i, s) for i, s in (
        (model.add_arc(a, b, c), True), (model.add_line(c, f), True),
        (model.add_arc(d, e, f), False), (model.add_line(a, d), False)))
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5, 2, 0, math.pi / 2)
    return model, model.add_face_from_loop(loop, surface=support), support


# A2/A3/D6/D7: decision 111 asks for main's sampled polygons with the contexts
# off, but the R4 default projection / membership route (material-domain band,
# native certified chart) is pinned with the contexts off by existing tests:
# test_mesher_model_contract::test_builtin_projection_is_batched_and_builds_trim_once,
# test_r4_angular_loop::test_default_scalar_and_batch_projection_admit_only_proved_material_feet,
# test_r4_angular_loop::test_projection_refuses_when_trim_band_cannot_be_certified,
# test_r4_default_ordering::test_default_rotated_cone_membership_proves_the_band,
# test_r4_input_range::test_a_stored_full_turn_support_is_checked_on_the_default_route[True],
# test_r4_default_native_uv::test_default_native_uv_uses_the_certified_chart.
# Owner/contract question; these xfail strictly until it is decided.
_ROUTE_CONFLICT = "open owner question: R4 default route pinned by existing tests vs decision 111"


@contextlib.contextmanager
def _contexts_on():
    with experimental_trim_membership(), experimental_angular_patch():
        yield


def test_a1_projection_after_serialisation_round_trip_does_not_refuse():
    model, face, support = _quarter_unit()
    model.set_face_parameterization(face, support)
    restored = from_dict(to_dict(model))
    _, _, distance = restored.project_to_face(face, (0.8, 0.6, 0.5))
    assert distance == 0.0


def test_d5_projection_with_equal_copied_chart_does_not_refuse():
    model, face, support = _quarter_radius5()
    model.set_face_parameterization(face, replace(support))
    projected, uv, distance = model.project_to_face(face, (4, 3, 1))
    assert distance == 0.0
    assert tuple(projected) == (4.0, 3.0, 1.0)
    assert uv == (0.4096655293982669, 0.5)


@pytest.mark.xfail(strict=True, reason=_ROUTE_CONFLICT)
@pytest.mark.parametrize("many", [False, True])
def test_a2_foot_inside_tolerance_band_stays_where_it_is(many):
    model, face, _ = _quarter_unit()
    target = (0.8, 0.6, 5e-10)
    if many:
        projected, uv, distance = model.project_to_face_many(face, np.asarray([target]))
        projected, uv, distance = projected[0], (float(uv[0, 0]), float(uv[0, 1])), float(distance[0])
    else:
        projected, uv, distance = model.project_to_face(face, target)
    assert distance == 0.0
    assert tuple(float(x) for x in projected) == (0.8, 0.6, 5e-10)
    assert uv == (0.4096655293982669, 5e-10)


@pytest.mark.xfail(strict=True, reason=_ROUTE_CONFLICT)
def test_d6_native_face_foot_inside_tolerance_band_stays_where_it_is():
    model, face, _ = _quarter_radius5()
    projected, uv, distance = model.project_to_face(face, (4, 3, 1e-11))
    assert distance == 0.0
    assert tuple(float(x) for x in projected) == (4.0, 3.0, 1e-11)


@pytest.mark.xfail(strict=True, reason=_ROUTE_CONFLICT)
@pytest.mark.parametrize("uv", [(1.0000000001, 0.5), (0.5, -1e-9)])
def test_a3_split_edge_face_contains_uv_uses_main_sampled_trim(uv):
    # Five edges: not the default native rectangle, so the former route was
    # the R4 MaterialDomain band (True / refusal); main's polygons say False.
    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, math.pi / 2)
    point = model.add_point
    low = [point(*support.evaluate(u, 0)) for u in (0, .25, .5, .75, 1)]
    high = [point(*support.evaluate(u, 1)) for u in (0, .5, 1)]
    face = model.add_face(
        [model.add_arc(*low[:3]), model.add_arc(*low[2:]), model.add_line(low[4], high[2]),
         model.add_arc(*high[::-1]), model.add_line(high[0], low[0])],
        (0, 2, 3, 4), surface=support)
    assert model.face_contains_uv(face, uv) is False
    assert model.face_contains_uv(face, (.5, -4e-10)) is False
    assert model.face_contains_uv(face, (.3, .5)) is True
    _, _, distance = model.project_to_face(face, (0.8, 0.6, 5e-10))
    assert distance == 0.0




@pytest.mark.xfail(strict=True, reason=_ROUTE_CONFLICT)
@pytest.mark.parametrize("uv", [(1.0000000001, 0.5), (0.5, -1e-9)])
def test_a3_native_rectangle_face_contains_uv_uses_main_sampled_trim(uv):
    model, face, _ = _quarter_unit()
    assert model.face_contains_uv(face, uv) is False


@pytest.mark.xfail(strict=True, reason=_ROUTE_CONFLICT)
def test_d7_face_contains_uv_off_is_main_and_on_keeps_r4_band():
    model, face, _ = _quarter_radius5()
    assert model.face_contains_uv(face, (.5, -4e-10)) is False
    # Contexts on: the R4 certified band admits the point (unchanged).
    with _contexts_on():
        assert model.face_contains_uv(face, (.5, -4e-10)) is True


def test_d7_contexts_on_keeps_the_r4_band():
    model, face, _ = _quarter_radius5()
    with _contexts_on():
        assert model.face_contains_uv(face, (.5, -4e-10)) is True


def _duck_cylinder():
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1)
    names = ("origin", "axis", "radial_direction", "radius", "height", "local_uv")
    return SimpleNamespace(**{name: getattr(support, name) for name in names})


def test_a6_duck_typed_cylinder_is_admitted_with_contexts_off():
    result = qualified_line_cylinder((-2, 0, 0.5), (1, 0, 0), _duck_cylinder())
    assert result.kind is IntersectionKind.CROSS
    assert result.diagnostics == ()
    assert len(result.components) == 2


def test_a6_duck_typed_cylinder_outside_patch_is_disjoint_with_contexts_off():
    result = qualified_line_cylinder((-2, 0, 1.5), (1, 0, 0), _duck_cylinder())
    assert result.kind is IntersectionKind.DISJOINT


def test_a6_duck_typed_cylinder_still_refused_with_contexts_on():
    with _contexts_on():
        result = qualified_line_cylinder((-2, 0, 0.5), (1, 0, 0), _duck_cylinder())
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert result.diagnostics == ("unsupported_angular_support",)
