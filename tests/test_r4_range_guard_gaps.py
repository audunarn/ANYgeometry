"""R4 owner decision 99: two older gaps in the supported-input-range guard (Codex, replay review round 1).

1. A save with trim membership off validates without the range. Its qualification must not be reused by a
   later query with trim membership on (serialization ``_qualified_documents``).
2. A stored cone keeps its range check when the face has a non-cone (planar) parameterization: containment
   and projection under trim membership refuse, as for a stored cylinder.
Ordinary results (in range, or trim membership off) are unchanged; saving keeps working (decisions 91, 94).
"""
import json
from math import pi

import numpy as np
import pytest

from anygeometry import Cone, EntityRef, GeometryModel, GeometryError, extract_model_closure, query_intersection
from anygeometry.entities import OrientedEdge
from anygeometry.intersections import IntersectionKind
from anygeometry.closure_source import qualify_model_closure_source
from anygeometry.r4_query_trim import QueryTrim
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership
from anygeometry.serialization import _qualified_model_state, to_dict
from anygeometry.surfaces import Plane
from anygeometry.tolerance import TolerancePolicy
from test_r4_cone_trim import frustum
from test_r4_trim_membership import _sector

TIGHT = TolerancePolicy(length=2.0**-60, relative_length=2.0**-72)
COARSE = TolerancePolicy(length=0.3, relative_length=2.0**-72)          # B4 for the sector (height 2)
OUTSIDE = [(_sector, TIGHT, "B3"), (_sector, COARSE, "B4"), (frustum, TIGHT, "B3")]


def _bytes(document):
    return json.dumps(document, sort_keys=True, allow_nan=False)


def _outside(build, tolerance):
    model, face = build()
    model.set_document_settings(tolerance=tolerance)
    return model, face


def _refuses_range(call, bound):
    with pytest.raises(GeometryError, match=f"input_range: {bound}"):
        with experimental_trim_membership():
            call()


@pytest.mark.parametrize("build, tolerance, bound", OUTSIDE)
def test_a_save_without_trim_membership_does_not_qualify_a_query_with_it(build, tolerance, bound):
    model, _ = _outside(build, tolerance)
    saved = to_dict(model)                                   # trim membership off: saves, no range check
    assert _bytes(to_dict(model)) == _bytes(saved)
    _refuses_range(lambda: _qualified_model_state(model), bound)
    with experimental_trim_membership():                     # saving with it on still works (decision 91)
        assert _bytes(to_dict(model)) == _bytes(saved)
    _refuses_range(lambda: _qualified_model_state(model), bound)
    assert _bytes(_qualified_model_state(model)) == _bytes(saved)    # trim membership off: unchanged


def test_a_warm_save_does_not_let_a_closure_source_skip_the_range():
    """Codex repro: the plate's closure qualifies its source; the warm save must not stand in for the range."""
    model, _ = _outside(_sector, TIGHT)
    a, b, c, d = model.add_points([(20., 0., 0.), (21., 0., 0.), (21., 1., 0.), (20., 1., 0.)])
    plate = model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    closure = extract_model_closure(model, [EntityRef("face", plate)])
    to_dict(model)
    with pytest.raises(GeometryError) as refusal:
        with experimental_trim_membership():
            qualify_model_closure_source(model, closure)
    chain, error = [], refusal.value
    while error is not None:
        chain.append(str(error))
        error = error.__cause__ or error.__context__
    assert any("input_range: B3" in message for message in chain), chain


@pytest.mark.parametrize("build", [_sector, frustum])
def test_in_range_qualification_is_reused_within_one_mode(build):
    model, _ = build()
    for enabled in (False, True):
        if enabled:
            with experimental_trim_membership():
                document = to_dict(model)
                assert _bytes(_qualified_model_state(model)) == _bytes(document)
        else:
            document = to_dict(model)
            assert _bytes(_qualified_model_state(model)) == _bytes(document)


def _planar(model, face):
    model.set_face_parameterization(face, Plane((0., 0., 0.), (10., 0., 0.), (0., 10., 0.)))
    return model, face


QUERIES = {
    "face_contains_uv": lambda model, face: model.face_contains_uv(face, (0.4, 0.4)),
    "project_to_face": lambda model, face: model.project_to_face(face, (3., 3., 1.)),
    "project_to_face_many": lambda model, face: model.project_to_face_many(face, [(3., 3., 1.), (6., 1., 0.5)]),
}


@pytest.mark.parametrize("query", sorted(QUERIES))
def test_a_planar_parameterized_stored_cone_keeps_the_range_check(query):
    model, face = _planar(*_outside(frustum, TIGHT))
    _refuses_range(lambda: QUERIES[query](model, face), "B3")
    with pytest.raises(TrimMembershipRefusal) as refusal:
        with experimental_trim_membership():
            QUERIES[query](model, face)
    assert (refusal.value.face_id, refusal.value.predicate) == (face, "input_range")
    QUERIES[query](model, face)                              # trim membership off: unchanged, no range check
    with experimental_trim_membership():                     # saving still works (decision 91)
        assert to_dict(model)


def _plain(value):
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    return np.asarray(value).tobytes() if isinstance(value, np.ndarray) else value


@pytest.mark.parametrize("query", sorted(QUERIES))
def test_an_in_range_planar_parameterized_cone_answers_as_before(query):
    model, face = _planar(*frustum())
    expected = _plain(QUERIES[query](model, face))
    with experimental_trim_membership():
        assert _plain(QUERIES[query](model, face)) == expected


# Codex review round 1 (decision 99): three more instances of the two classes.

class _ConeKind(Cone):
    """A Cone subclass: outside the typed range check (B1 compares types by identity)."""


def test_a_planar_parameterized_cone_subclass_answers_as_before():
    model = GeometryModel()
    a, b, c, d, e, f = model.add_points([(k*x, k*y, z) for k, z in ((1, 0), (2, 2)) for x, y in ((5, 0), (4, 3), (0, 5))])
    edges = model.add_arc(a, b, c), model.add_line(c, f), model.add_arc(d, e, f), model.add_line(a, d)
    loop = tuple(OrientedEdge(edge, on) for edge, on in zip(edges, (True, True, False, False)))
    face = model.add_face_from_loop(loop, surface=_ConeKind((0, 0, 0), (0, 0, 1), (1, 0, 0), 5, 10, 2, 0, pi/2))
    model.set_document_settings(tolerance=TIGHT)            # outside the range, if it were a Cone
    model, face = _planar(model, face)
    for query in sorted(QUERIES):
        expected = _plain(QUERIES[query](model, face))
        with experimental_trim_membership():
            assert _plain(QUERIES[query](model, face)) == expected


def test_a_warm_query_trim_rebinds_after_the_model_changes():
    model, face = _sector()
    warm = QueryTrim(model, face)
    assert warm.contains((4., 3., 1.), model.tolerance.length)
    model.set_document_settings(tolerance=TIGHT)
    for trim in (QueryTrim(model, face), warm):
        with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
            with experimental_trim_membership():
                trim.contains((4., 3., 1.), model.tolerance.length)


def test_the_planar_boundary_shortcut_checks_the_stored_cone_range():
    """Codex r1/r2: with a Plane-supported square the shortcut certified the cap arc as contained, unguarded."""
    model, cone = frustum()
    a, b, c, d = model.add_points([(-2., -2., 0.), (12., -2., 0.), (12., 12., 0.), (-2., 12., 0.)])
    square = model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)],
                            surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    operands = model.handle("face", square), model.handle("face", cone)
    with experimental_trim_membership():
        expected = (query_intersection(model, *operands).kind, query_intersection(model, *operands[::-1]).kind)
    model.set_document_settings(tolerance=TIGHT)
    for pair in (operands, operands[::-1]):                  # the face-pair refusal of query_intersection
        with experimental_trim_membership():
            refused = query_intersection(model, *pair)
        assert refused.kind is IntersectionKind.UNCLASSIFIED
        assert any("input_range: B3" in diagnostic for diagnostic in refused.diagnostics), refused.diagnostics
    model.set_document_settings(tolerance=TolerancePolicy())
    with experimental_trim_membership():                     # in range: as before
        assert (query_intersection(model, *operands).kind,
                query_intersection(model, *operands[::-1]).kind) == expected


def test_the_planar_boundary_shortcut_refusal_is_final():
    """Codex r3 (decision 99): at 1/128 scale the callers discarded the refusal and the bounds check said DISJOINT."""
    s, z = 1/128, -2.0**-11                                  # the square lies 2^-11 below the lower arc
    model = GeometryModel()
    a, b, c, d, e, f = model.add_points([(k*x*s, k*y*s, h*s) for k, h in ((1, 0), (2, 2))
                                         for x, y in ((5, 0), (4, 3), (0, 5))])
    edges = model.add_arc(a, b, c), model.add_line(c, f), model.add_arc(d, e, f), model.add_line(a, d)
    loop = tuple(OrientedEdge(edge, on) for edge, on in zip(edges, (True, True, False, False)))
    cone = model.add_face_from_loop(loop, surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 5*s, 10*s, 2*s, 0, pi/2))
    p, q, r, t = model.add_points([(-2*s, -2*s, z), (12*s, -2*s, z), (12*s, 12*s, z), (-2*s, 12*s, z)])
    square = model.add_face([model.add_line(p, q), model.add_line(q, r), model.add_line(r, t), model.add_line(t, p)],
                            surface=Plane((0., 0., z), (14*s, 0., 0.), (0., 14*s, 0.)))
    model.set_document_settings(tolerance=TolerancePolicy(length=2.0**-60, relative_length=2.0**-10))
    operands = model.handle("face", square), model.handle("face", cone)
    for pair in (operands, operands[::-1]):
        with experimental_trim_membership():
            refused = query_intersection(model, *pair)
        assert refused.kind is IntersectionKind.UNCLASSIFIED, (refused.kind, refused.diagnostics)
        assert any("input_range: B3" in diagnostic for diagnostic in refused.diagnostics), refused.diagnostics
        assert query_intersection(model, *pair).kind is IntersectionKind.CONTAINED   # trim membership off: unchanged
