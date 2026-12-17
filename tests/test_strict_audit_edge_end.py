"""A vertex on an edge is excused as the edge's end only when it is at that end in metres.

Owner decision 143.  The vertex-edge check used to excuse any vertex whose closest edge
parameter was within ``effective_parameter`` of 0 or 1.  That tolerance has a dimensionless
floor (1e-10), so on a 100 m edge it excused a free vertex 9e-9 m from the end, nine times
the 1e-9 m length tolerance, and the model was certified.
"""

from __future__ import annotations

from math import cos, sin

import pytest

from anygeometry import GeometryModel, strict_audit
from anygeometry.audit import AuditCode


def _codes(model):
    report = strict_audit(model)
    return report.certifiable, {issue.code for issue in report.issues}


def _line(length, point, *, reverse=False):
    model = GeometryModel()
    a, b = model.add_points([(0.0, 0.0, 0.0), (length, 0.0, 0.0)])
    model.add_line(b, a) if reverse else model.add_line(a, b)
    model.add_points([point])
    return model


def _assert_t_junction(model):
    certifiable, codes = _codes(model)
    assert not certifiable
    assert codes == {AuditCode.VERTEX_EDGE_T_JUNCTION}


def test_reported_case_100_m_edge_vertex_9e_9_m_from_the_end():
    _assert_t_junction(_line(100.0, (9e-9, 0.0, 0.0)))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("far_end", [False, True])
@pytest.mark.parametrize(
    "length,gap",
    [
        (0.01, 5e-9),
        (1.0, 5e-9),
        (10.0, 5e-9),
        (100.0, 9e-9),
        (300.0, 2.7e-8),
        (1000.0, 9e-8),
        (5000.0, 4.5e-7),
        (1.0e5, 9e-6),
    ],
)
def test_vertex_just_outside_tolerance_is_a_t_junction_at_either_end(length, gap, far_end, reverse):
    x = length - gap if far_end else gap
    _assert_t_junction(_line(length, (x, 0.0, 0.0), reverse=reverse))


@pytest.mark.parametrize("length", [1.0, 100.0, 5000.0])
def test_vertex_in_the_interior_is_unchanged(length):
    _assert_t_junction(_line(length, (0.37 * length, 0.0, 0.0)))


def test_oblique_offset_within_tolerance_on_each_axis_but_not_in_distance():
    # 8e-10 along and 8e-10 across: on the edge, but 1.13e-9 m from its end.
    _assert_t_junction(_line(1.0, (8e-10, 8e-10, 0.0)))


def test_within_the_edge_tolerance_but_not_the_vertex_tolerance():
    # A 5 km edge has a 5e-9 m incidence tolerance; two vertices 3e-9 m apart do not
    # coincide (1e-9 m), so the end cannot excuse this vertex: nothing else would report it.
    _assert_t_junction(_line(5000.0, (3e-9, 0.0, 0.0)))


@pytest.mark.parametrize("far_end", [False, True])
@pytest.mark.parametrize("length", [0.01, 1.0, 100.0, 5000.0])
def test_vertex_truly_at_an_end_is_a_coincidence_and_not_a_t_junction(length, far_end):
    gap = 5e-10
    x = length - gap if far_end else gap
    certifiable, codes = _codes(_line(length, (x, 0.0, 0.0)))
    assert not certifiable
    assert codes == {AuditCode.VERTEX_COINCIDENCE}


@pytest.mark.parametrize("length", [1.0, 100.0, 5000.0])
def test_vertex_clear_of_the_edge_still_certifies(length):
    assert _codes(_line(length, (9e-9, 1e-3, 0.0))) == (True, set())


@pytest.mark.parametrize("far_end", [False, True])
def test_arc_vertex_just_outside_tolerance_is_a_t_junction(far_end):
    radius, sweep, gap = 100.0, 1.0, 9e-9
    model = GeometryModel()
    a, via, b = model.add_points(
        [(radius * cos(t), radius * sin(t), 0.0) for t in (0.0, sweep / 2, sweep)]
    )
    model.add_arc(a, via, b)
    angle = sweep - gap / radius if far_end else gap / radius
    model.add_points([(radius * cos(angle), radius * sin(angle), 0.0)])
    _assert_t_junction(model)


def test_shared_end_vertex_of_two_edges_still_certifies():
    model = GeometryModel()
    a, b, c = model.add_points([(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0)])
    model.add_line(a, b)
    model.add_line(b, c)
    assert _codes(model) == (True, set())


@pytest.mark.parametrize("start_x", [-1e-26, 0.0])
def test_changed_region_audit_reports_the_coincidence_it_excuses(start_x, monkeypatch):
    """The end excuses the vertex, so the vertex pair must be classified, candidate or not.

    A changed-region audit only pairs seeds with their neighbours.  Here the query around
    the new vertex is made to miss the end vertex (with ``start_x = -1e-26`` it misses by
    rounding on its own), so the pair exists only through the edge.
    """

    from anygeometry import audit_changed_region
    from anygeometry.spatial import AABBTree

    model = GeometryModel()
    a, b = model.add_points([(start_x, 0.0, 0.0), (100.0, 0.0, 0.0)])
    model.add_line(a, b)
    (free,) = model.add_points([(1e-9 if start_x else 5e-10, 0.0, 0.0)])
    change = model.last_change_set

    original = AABBTree.query
    query_regions = AABBTree.query_regions

    def without_end(result):
        keys = tuple(key for key in result.keys if key != ("vertex", a))
        return type(result)(keys, result.diagnostics)

    model._spatial()
    monkeypatch.setattr(AABBTree, "query", lambda self, *x, **k: without_end(original(self, *x, **k)))
    monkeypatch.setattr(AABBTree, "query_regions",
                        lambda self, *x, **k: without_end(query_regions(self, *x, **k)))
    report = audit_changed_region(model, change)
    codes = {issue.code for issue in report.issues}
    assert AuditCode.VERTEX_EDGE_T_JUNCTION not in codes
    assert AuditCode.VERTEX_COINCIDENCE in codes
    assert not report.certifiable


@pytest.mark.parametrize("reverse", [False, True])
def test_changed_region_audit_reports_every_end_that_could_excuse(reverse, monkeypatch):
    """Both ends of a tiny edge can excuse the vertex; the answer must not depend on orientation."""

    from anygeometry import audit_changed_region
    from anygeometry.spatial import AABBTree

    model = GeometryModel()
    ends = model.add_points([(0.0, 0.0, 0.0), (1.1e-9, 1.1e-9, 0.0)])
    model.add_line(*(ends[::-1] if reverse else ends))
    (free,) = model.add_points([(0.55e-9, 0.55e-9, 0.0)])
    change = model.last_change_set

    hidden = {("vertex", end) for end in ends}

    def without_ends(result):
        keys = tuple(key for key in result.keys if key not in hidden)
        return type(result)(keys, result.diagnostics)

    original = AABBTree.query
    query_regions = AABBTree.query_regions
    model._spatial()
    monkeypatch.setattr(AABBTree, "query", lambda self, *x, **k: without_ends(original(self, *x, **k)))
    monkeypatch.setattr(AABBTree, "query_regions",
                        lambda self, *x, **k: without_ends(query_regions(self, *x, **k)))
    report = audit_changed_region(model, change)
    paired = {
        frozenset(e.id for e in issue.entities if e.kind == "vertex")
        for issue in report.issues if issue.code is AuditCode.VERTEX_COINCIDENCE
    }
    assert paired >= {frozenset((free, end)) for end in ends}
