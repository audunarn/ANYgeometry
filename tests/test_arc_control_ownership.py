"""Arc control ownership after splitting (docs/ARC_CONTROL_OWNERSHIP.md)."""
from collections import Counter
from math import cos, pi, sin

import pytest
from anygeometry import (Cylinder, GeometryError, GeometryModel, OrientedEdge,
                         VertexRole, from_dict, to_dict)

CUT = 0.55


def _tube(mode, reverse_top=False):
    """Quarter cylinder face; the top rim is one arc split at CUT ('split'),
    or authored as two arcs from the start ('authored')."""
    m = GeometryModel()
    pipe = Cylinder((0., 0., 3.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., pi / 2)

    def pt(angle, z):
        return m.add_point(cos(angle), sin(angle), 3. + z)

    b0, b1 = pt(0, 0), pt(pi / 2, 0)
    t0, t1 = pt(0, 1), pt(pi / 2, 1)
    bottom = m.add_arc(b0, pt(pi / 4, 0), b1)
    side0, side1 = m.add_line(b0, t0), m.add_line(b1, t1)
    a0, a1 = (t1, t0) if reverse_top else (t0, t1)
    # the cut sits at CUT of the arc as authored (from a0 toward a1)
    ang = (lambda f: (1 - f) * pi / 2) if reverse_top else (lambda f: f * pi / 2)
    if mode == "authored":
        tm = pt(ang(CUT), 1)
        top_edges = [m.add_arc(a0, pt(ang(CUT / 2), 1), tm),
                     m.add_arc(tm, pt(ang((1 + CUT) / 2), 1), a1)]
    else:
        top = m.add_arc(a0, pt(ang(.5), 1), a1)
        _, top_edges = m.split_edge(top, CUT)
        top_edges = list(top_edges)
    loop = [OrientedEdge(bottom, True), OrientedEdge(side1, True)]
    if reverse_top:
        loop += [OrientedEdge(e, True) for e in top_edges]
    else:
        loop += [OrientedEdge(e, False) for e in reversed(top_edges)]
    loop += [OrientedEdge(side0, False)]
    face = m.add_face_from_loop(tuple(loop), surface=pipe)
    m.add_sheet((face,))
    return m, top_edges


def _controls(m, edges):
    return [m.edges[e].curve.via_vertex for e in edges]


def _report(m, edges):
    audit = m.strict_audit()
    roles = [m.vertex_role(v).value for v in _controls(m, edges)]
    return roles, bool(audit.certifiable), Counter(i.code.value for i in audit.issues)


def _vertex_issues(m):
    return {(i.code.value, e.id) for i in m.strict_audit().issues
            for e in i.entities if e.kind == "vertex"}


def _reload(m):
    return from_dict(to_dict(m))


CASES = [(mode, rev) for mode in ("authored", "split") for rev in (False, True)]


@pytest.mark.parametrize("reverse_top", (False, True))
@pytest.mark.parametrize("reload", (False, True))
def test_split_arcs_match_authored_arcs(reverse_top, reload):
    reports = {}
    for mode in ("authored", "split"):
        m, edges = _tube(mode, reverse_top)
        if reload:
            m = _reload(m)
        reports[mode] = _report(m, edges)
    assert reports["authored"] == (["curve_control"] * 2, True, Counter())
    assert reports["split"][0] == reports["authored"][0]
    # the retained user via point (original rim control) is the only residue,
    # and it is still reported (fail closed), by identity
    m, edges = _tube("split", reverse_top)
    if reload:
        reloaded = _reload(m)
        assert set(m.construction_vertices) == set(reloaded.construction_vertices)
        assert set(_controls(m, edges)) <= set(reloaded.construction_vertices)
        m = reloaded
    stray = [v for v in m.vertices if not m.edges_using_vertex(v)
             and not m.control_edges_using_vertex(v)]
    assert len(stray) == 1
    assert not reports["split"][1]
    assert _vertex_issues(m) == {("vertex_edge_t_junction", stray[0]),
                                 ("vertex_face_interior", stray[0])}
    # no issue other than those two, by code
    assert set(reports["split"][2]) == {"vertex_edge_t_junction", "vertex_face_interior"}
    assert sum(reports["split"][2].values()) == 2


@pytest.mark.parametrize("reverse_top", (False, True))
@pytest.mark.parametrize("reload", (False, True))
def test_split_then_caller_retires_its_own_unused_via(reverse_top, reload):
    """Caller owns authored points: it removes the old via on its own copy."""
    m2, edges = _tube("split", reverse_top)
    # find the unreferenced original via (user authored, no uses)
    stray = [v for v in m2.vertices
             if not m2.edges_using_vertex(v) and not m2.control_edges_using_vertex(v)]
    assert len(stray) == 1
    m2.remove_vertex(stray[0])
    if reload:
        m2 = _reload(m2)
    roles, certifiable, issues = _report(m2, edges)
    assert roles == ["curve_control"] * 2 and certifiable and not issues


def test_control_that_is_also_an_endpoint_stays_mixed():
    m, edges = _tube("split")
    via = m.edges[edges[0]].curve.via_vertex
    other = m.add_point(0.1, 0.2, 9.)
    m.add_line(via, other)
    assert m.vertex_role(via) is VertexRole.MIXED
    assert ("vertex_face_interior", via) in _vertex_issues(m)


def test_construction_point_used_as_endpoint_stays_mixed():
    m, edges = _tube("split")
    # construction + topological (no control use) is mixed, not control
    m2 = GeometryModel()
    a, b = m2.add_point(0, 0, 0), m2.add_point(1, 0, 0)
    m2.add_line(a, b)
    m2.mark_construction_vertices((a,))
    assert m2.vertex_role(a) is VertexRole.MIXED


def test_genuinely_unshared_vertex_still_errors():
    m, edges = _tube("authored")
    stray = m.add_point(cos(.3), sin(.3), 3.5)  # on the face interior
    assert m.vertex_role(stray) is VertexRole.TOPOLOGICAL
    codes = {i.code.value for i in m.strict_audit().issues}
    assert "vertex_face_interior" in codes


def test_construction_alone_and_control_alone_unchanged():
    m = GeometryModel()
    p = m.add_point(0, 0, 0)
    m.mark_construction_vertices((p,))
    assert m.vertex_role(p) is VertexRole.CONSTRUCTION
    assert m.vertex_role(m.add_point(1, 1, 1)) is VertexRole.TOPOLOGICAL
