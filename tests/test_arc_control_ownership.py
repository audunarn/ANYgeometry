"""Arc control ownership after splitting (docs/ARC_CONTROL_OWNERSHIP.md)."""
from collections import Counter
from math import cos, pi, sin

import pytest
from anygeometry import (Cylinder, EntityRef, GeometryError, GeometryModel, OrientedEdge,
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


def _stray(m):
    return [v for v in m.vertices
            if not m.edges_using_vertex(v) and not m.control_edges_using_vertex(v)]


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
    # owner decision 135: the replaced via is retired, so the split model audits
    # exactly like the directly authored seam
    assert reports["split"] == reports["authored"]


@pytest.mark.parametrize("reverse_top", (False, True))
@pytest.mark.parametrize("reload", (False, True))
def test_split_then_caller_retires_its_own_unused_via(reverse_top, reload):
    """Caller owns authored points: it removes the old via on its own copy."""
    m2, edges = _tube("split", reverse_top)
    stray = _stray(m2)
    assert len(stray) == 1
    m2.remove_vertex(stray[0])
    assert not m2.retired_controls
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


# ---- owner decision 135: split retires the replaced control role, keeps provenance
def _split_with_tags(reverse_top):
    m = GeometryModel()
    # build as _tube("split") but tag/group the original via before the split
    pipe = Cylinder((0., 0., 3.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., pi / 2)
    pt = lambda a, z: m.add_point(cos(a), sin(a), 3. + z)  # noqa: E731
    b0, b1, t0, t1 = pt(0, 0), pt(pi / 2, 0), pt(0, 1), pt(pi / 2, 1)
    bottom = m.add_arc(b0, pt(pi / 4, 0), b1)
    s0, s1 = m.add_line(b0, t0), m.add_line(b1, t1)
    a0, a1 = (t1, t0) if reverse_top else (t0, t1)
    old_via = pt(pi / 4, 1)
    top = m.add_arc(a0, old_via, a1)
    m.tag(EntityRef("vertex", old_via), "authored-rim-control")
    m.add_to_group("rim", [EntityRef("vertex", old_via)])
    position = tuple(m.vertex_position(old_via))
    _, top_edges = m.split_edge(top, CUT)
    top_edges = list(top_edges)
    loop = [OrientedEdge(bottom, True), OrientedEdge(s1, True)]
    loop += ([OrientedEdge(e, True) for e in top_edges] if reverse_top
             else [OrientedEdge(e, False) for e in reversed(top_edges)])
    loop += [OrientedEdge(s0, False)]
    m.add_sheet((m.add_face_from_loop(tuple(loop), surface=pipe),))
    return m, top, top_edges, old_via, position


@pytest.mark.parametrize("reverse_top", (False, True))
@pytest.mark.parametrize("reload", (False, True))
def test_split_retires_old_via_with_provenance(reverse_top, reload):
    m, top, top_edges, via, position = _split_with_tags(reverse_top)
    if reload:
        m = _reload(m)
    assert via in m.vertices and tuple(m.vertex_position(via)) == position
    assert m.vertex_role(via) is VertexRole.RETIRED_CONTROL
    assert m.retired_controls[via] == (top,)
    assert m.replacement_history()[EntityRef("edge", top)] == tuple(
        EntityRef("edge", e) for e in top_edges)
    assert "authored-rim-control" in m.tags[EntityRef("vertex", via)]
    assert via in {r.id for r in m.groups["rim"]}
    audit = m.strict_audit()
    assert audit.certifiable and not audit.issues
    assert [m.vertex_role(v).value for v in _controls(m, top_edges)] == ["curve_control"] * 2


def test_retirement_is_incremental_audit_clean():
    m, top, top_edges, via, _ = _split_with_tags(False)
    assert not m.strict_audit().issues


def test_reusing_a_retired_point_ends_the_retirement():
    m, top, top_edges, via, _ = _split_with_tags(False)
    other = m.add_point(0.1, 0.2, 9.)
    line = m.add_line(via, other)
    assert via not in m.retired_controls
    assert m.vertex_role(via) is VertexRole.TOPOLOGICAL
    assert ("vertex_face_interior", via) in _vertex_issues(m)
    m.remove_edge(line)
    assert via not in m.retired_controls  # never silently re-retired
    assert m.vertex_role(via) is VertexRole.TOPOLOGICAL
    # as a control of a new arc: curve_control, still not retired
    m2, _, _, via2, _ = _split_with_tags(True)
    p, q = m2.add_point(0., 0., 9.), m2.add_point(1., 0., 9.)
    arc = m2.add_arc(p, via2, q)
    assert via2 not in m2.retired_controls
    assert m2.vertex_role(via2) is VertexRole.CURVE_CONTROL
    m2.remove_edge(arc)
    assert m2.vertex_role(via2) is VertexRole.TOPOLOGICAL


@pytest.mark.parametrize("use", ("endpoint", "control"))
def test_a_shared_old_via_is_not_retired(use):
    m = GeometryModel()
    a, b, c, d = (m.add_point(float(i), 0., 0.) for i in range(4))
    via = m.add_point(1., 1., 0.)
    top = m.add_arc(a, via, b)
    if use == "endpoint":
        m.add_line(via, c)
    else:
        m.add_arc(c, via, d)
    m.split_edge(top, .5)
    assert via not in m.retired_controls
    # the replaced arc no longer controls it: only its other (real) use remains
    expected = VertexRole.TOPOLOGICAL if use == "endpoint" else VertexRole.CURVE_CONTROL
    assert m.vertex_role(via) is expected


def test_split_rollback_leaves_no_record():
    m = GeometryModel()
    a, b = m.add_point(0, 0, 0), m.add_point(2, 0, 0)
    via = m.add_point(1, 1, 0)
    top = m.add_arc(a, via, b)
    before = to_dict(m)
    with pytest.raises(RuntimeError):
        with m.transaction():
            m.split_edge(top, .5)
            assert via in m.retired_controls
            raise RuntimeError
    assert not m.retired_controls
    after = to_dict(m)
    # id counters are not rolled back (pre-existing); everything else is restored
    for doc in (before, after):
        doc.pop("checksum"), doc.pop("id_state", None)
    assert after == before


def test_clone_and_topology_snapshot_keep_the_record():
    m, top, _, via, _ = _split_with_tags(False)
    assert m.clone().retired_controls == {via: (top,)}
    other = GeometryModel()
    other.restore_topology(m.topology_snapshot())
    assert other.retired_controls == {via: (top,)}


def test_serialization_adds_the_record_only_when_present():
    ordinary, _ = _tube("authored")
    assert "retired_controls" not in to_dict(ordinary)
    m, top, _, via, _ = _split_with_tags(False)
    doc = to_dict(m)
    assert doc["retired_controls"] == [{"vertex_id": via, "replaced_edges": [top]}]
    assert doc["version"] >= 15
    assert to_dict(from_dict(doc)) == doc


def test_loading_rejects_inconsistent_records():
    import copy
    m, top, top_edges, via, _ = _split_with_tags(False)
    good = to_dict(m)

    def bad(mutate):
        doc = copy.deepcopy(good)
        mutate(doc)
        with pytest.raises(GeometryError):
            from_dict(doc)

    bad(lambda d: d["retired_controls"].append(dict(d["retired_controls"][0])))   # duplicate
    bad(lambda d: d["retired_controls"][0].update(vertex_id=10 ** 6))             # missing vertex
    bad(lambda d: d["retired_controls"][0].update(replaced_edges=[top_edges[0]]))  # live edge
    bad(lambda d: d["retired_controls"][0].update(replaced_edges=[10 ** 6]))       # unknown edge
    bad(lambda d: d["retired_controls"][0].update(vertex_id=m.edges[top_edges[0]].start))  # used vertex
    bad(lambda d: d.update(version=14))                                           # key before its version


def test_cleaner_and_author_removal():
    from anygeometry import cleaner
    m, top, _, via, _ = _split_with_tags(False)
    assert not cleaner._unused_vertex(m, via)
    m.remove_vertex(via)  # authored data: the author may delete it
    assert via not in m.vertices and via not in m.retired_controls


def test_split_at_the_middle_matches_authored_middle():
    m = GeometryModel()
    a, b = m.add_point(0, 0, 0), m.add_point(2, 0, 0)
    via = m.add_point(1, 1, 0)
    top = m.add_arc(a, via, b)
    new_vertex, _ = m.split_edge(top, .5)
    assert m.vertex_role(via) is VertexRole.RETIRED_CONTROL
    assert new_vertex in m.vertices


# ---- Codex round 1 on decision 135 (each failed on the first implementation)
def _resign(doc):
    from anygeometry.serialization import _checksum
    doc.pop("checksum", None)
    doc["checksum"] = _checksum(doc)
    return doc


def test_incremental_audit_sees_the_end_of_a_retirement():
    m, top, top_edges, via, _ = _split_with_tags(False)
    other = m.add_point(0.1, 0.2, 9.)
    with m.transaction():
        line = m.add_line(via, other)
        m.remove_edge(line)
    assert ("vertex_face_interior", via) in _vertex_issues(m)  # full audit
    changed = m.audit_changed_region(m.last_change_set)
    found = {(i.code.value, e.id) for i in changed.issues for e in i.entities if e.kind == "vertex"}
    assert ("vertex_face_interior", via) in found


def test_loading_rejects_records_without_a_replacement_or_with_shared_edges():
    m, top, top_edges, via, _ = _split_with_tags(False)
    stray = m.add_point(cos(.3), sin(.3), 3.5)
    other = m.add_point(0.1, 0.2, 9.)
    gone = m.add_line(stray, other)
    m.remove_edge(gone)  # a deleted edge whose replacement list is empty
    doc = to_dict(m)
    doc["retired_controls"].append({"vertex_id": stray, "replaced_edges": [gone]})
    with pytest.raises(GeometryError):
        from_dict(_resign(doc))
    doc = to_dict(m)
    doc["retired_controls"].append({"vertex_id": stray, "replaced_edges": [top]})
    with pytest.raises(GeometryError):  # two points claim the same replaced arc
        from_dict(_resign(doc))


def test_the_key_is_rejected_below_schema_15():
    from anygeometry.serialization import SCHEMA
    for version in (1, 2, 3, 4, 5, 14):
        with pytest.raises(GeometryError, match="retired_controls"):
            from_dict({"schema": SCHEMA, "version": version,
                       "retired_controls": [{"vertex_id": 1, "replaced_edges": [1]}]})


def test_a_retired_point_cannot_be_marked_construction():
    m, top, _, via, _ = _split_with_tags(False)
    with pytest.raises(GeometryError):
        m.mark_construction_vertices((via,))
    assert via in m.retired_controls and via not in m.construction_vertices
    assert to_dict(m)["retired_controls"]  # still serializable


def test_restore_copies_records_as_immutable_tuples():
    m, top, _, via, _ = _split_with_tags(False)
    snap = m.topology_snapshot()
    snap["retired_controls"] = {via: [top]}
    other = GeometryModel()
    other.restore_topology(snap)
    assert other.retired_controls[via] == (top,)
    assert isinstance(other.retired_controls[via], tuple)
    snap["retired_controls"][via].append(99)
    assert other.retired_controls[via] == (top,)


def test_required_version_reports_the_record():
    from anygeometry.serialization import required_version
    m, *_ = _split_with_tags(False)
    assert required_version(to_dict(m)) >= 15


def test_scope_inventory_is_unchanged_for_ordinary_models():
    from anygeometry import authored_constraint_scope as scope
    ordinary, _ = _tube("authored")
    doc = to_dict(ordinary)
    inventory = scope._document_inventory(doc) if hasattr(scope, "_document_inventory") else None
    if inventory is not None:
        assert "retired_controls" not in inventory["opaque_unqualified"]


def test_an_attachment_on_a_retired_point_ends_the_retirement():
    from anygeometry import (AttachmentEvidence, AttachmentKind, AttachmentTargetKind,
                             ParameterRange)
    m, top, _, via, _ = _split_with_tags(False)
    face = next(iter(m.faces))
    m.add_attachment(None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, face,
                     ParameterRange.point(0.), (ParameterRange.point(.5), ParameterRange.point(.5)),
                     source_kind="vertex", source_id=via, evidence=AttachmentEvidence.EXACT)
    assert via not in m.retired_controls


# ---- Codex round 2 on decision 135
def test_a_member_orientation_reference_ends_the_retirement():
    m, top, _, via, _ = _split_with_tags(False)
    a, b = m.add_point(5., 5., 9.), m.add_point(6., 5., 9.)
    line = m.add_line(a, b)
    m.add_member([line], orientation_reference=("vertex", via))
    assert via not in m.retired_controls
    assert ("vertex_face_interior", via) in _vertex_issues(m)
    changed = m.audit_changed_region(m.last_change_set)
    assert ("vertex_face_interior", via) in {
        (i.code.value, e.id) for i in changed.issues for e in i.entities if e.kind == "vertex"}


def test_loading_rejects_a_record_that_names_a_replaced_line():
    m = GeometryModel()
    a, b = m.add_point(0, 0, 0), m.add_point(2, 0, 0)
    line = m.add_line(a, b)
    m.split_edge(line, .5)
    stray = m.add_point(.5, 0, 0)
    doc = to_dict(m)
    doc["retired_controls"] = [{"vertex_id": stray, "replaced_edges": [line]}]
    doc["version"] = 15
    with pytest.raises(GeometryError):
        from_dict(_resign(doc))


def test_restore_rejects_non_integral_ids():
    m, top, _, via, _ = _split_with_tags(False)
    snap = m.topology_snapshot()
    other = GeometryModel()
    for bad in ({via + .75: [top]}, {via: [top + .5]}):
        snap["retired_controls"] = bad
        with pytest.raises(GeometryError):
            other.restore_topology(snap)


def test_required_version_counts_an_empty_record_list():
    from anygeometry.serialization import SCHEMA, required_version
    assert required_version({"schema": SCHEMA, "retired_controls": []}) >= 15


def test_incremental_audit_sees_an_attachment_or_member_leave_a_vertex():
    from anygeometry import (AttachmentEvidence, AttachmentKind, AttachmentTargetKind,
                             ParameterRange)
    m, top, _, via, _ = _split_with_tags(False)
    face = next(iter(m.faces))
    att = m.add_attachment(None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE, face,
                           ParameterRange.point(0.), (ParameterRange.point(.5), ParameterRange.point(.5)),
                           source_kind="vertex", source_id=via, evidence=AttachmentEvidence.EXACT)
    m.remove_attachment(att)
    assert ("vertex_face_interior", via) in _vertex_issues(m)
    changed = m.audit_changed_region(m.last_change_set)
    assert ("vertex_face_interior", via) in {
        (i.code.value, e.id) for i in changed.issues for e in i.entities if e.kind == "vertex"}


# ---- Codex round 3 on decision 135
def test_loading_traces_provenance_to_live_arcs_and_checks_the_via_lies_on_them():
    m = GeometryModel()
    a, b = m.add_point(0, 0, 0), m.add_point(2, 0, 0)
    line = m.add_line(a, b)
    _, (c1, c2) = m.split_edge(line, .5)
    m.split_edge(c1, .5)
    m.split_edge(c2, .5)           # the original line now has only grand-children
    stray = m.add_point(.5, 0, 0)
    doc = to_dict(m)
    doc["retired_controls"] = [{"vertex_id": stray, "replaced_edges": [line]}]
    doc["version"] = 15
    with pytest.raises(GeometryError):
        from_dict(_resign(doc))
    # a genuine replaced arc attributed to a point that is not on it
    m2, top, _, via, _ = _split_with_tags(False)
    far = m2.add_point(7., 7., 7.)
    doc = to_dict(m2)
    doc["retired_controls"].append({"vertex_id": far, "replaced_edges": [top]})
    with pytest.raises(GeometryError):
        from_dict(_resign(doc))


def test_restore_rejects_a_conflicting_record_instead_of_dropping_it():
    m, top, _, via, _ = _split_with_tags(False)
    a, b = m.add_point(5., 5., 9.), m.add_point(6., 5., 9.)
    line = m.add_line(a, b)
    free = m.add_point(8., 8., 8.)
    member = m.add_member([line], orientation_reference=("vertex", free))
    snap = m.topology_snapshot()
    snap["retired_controls"] = {free: (9999,)}
    other = GeometryModel()
    with pytest.raises(GeometryError):
        other.restore_topology(snap)


def test_a_copied_retired_point_is_a_plain_authored_point():
    """Documented limit: insertion carries no retirement (its replaced edge is not copied)."""
    from anygeometry.editing import insert_model
    m, top, _, via, _ = _split_with_tags(False)
    dest = GeometryModel()
    result = insert_model(dest, m)
    assert not dest.retired_controls
    copy = result.mapped(EntityRef("vertex", via)).id
    assert dest.vertex_role(copy) is VertexRole.TOPOLOGICAL


# ---- Codex round 4 on decision 135
def _plain_split(t=.5):
    m = GeometryModel()
    a, b = m.add_point(0, 0, 0), m.add_point(2, 0, 0)
    via = m.add_point(1, 1, 0)
    top = m.add_arc(a, via, b)
    _, kids = m.split_edge(top, t)
    return m, top, kids, via


def test_later_edits_of_the_replaced_seam_make_the_retirement_inert_not_corrupt():
    m, top, kids, via = _plain_split(.3)   # the old via lies on the second child
    assert m.vertex_role(via) is VertexRole.RETIRED_CONTROL
    m.remove_edge(kids[1])
    assert to_dict(m)  # no commit/serialise inconsistency
    assert m.vertex_role(via) is not VertexRole.RETIRED_CONTROL


def test_moving_the_retired_point_off_the_arc_makes_it_inert():
    m, top, kids, via = _plain_split()
    m.move_point(via, 7., 7., 7.)
    assert to_dict(m)
    assert m.vertex_role(via) is not VertexRole.RETIRED_CONTROL


def test_loading_rejects_empty_leaves_for_an_unrelated_vertex():
    m = GeometryModel()
    a, b = m.add_point(0, 0, 0), m.add_point(2, 0, 0)
    line = m.add_line(a, b)
    _, (c1, c2) = m.split_edge(line, .5)
    m.remove_edge(c1)
    m.remove_edge(c2)
    stray = m.add_point(5, 5, 5)
    doc = to_dict(m)
    doc["retired_controls"] = [{"vertex_id": stray, "replaced_edges": [line]}]
    doc["version"] = 15
    with pytest.raises(GeometryError):
        from_dict(_resign(doc))


@pytest.mark.parametrize("use", ("member", "attachment"))
def test_restore_rejects_a_record_on_a_point_that_has_a_use(use):
    from anygeometry import (AttachmentEvidence, AttachmentKind, AttachmentTargetKind,
                             ParameterRange)
    m, top, _, via, _ = _split_with_tags(False)
    record = dict(m.retired_controls)
    if use == "member":
        a, b = m.add_point(5., 5., 9.), m.add_point(6., 5., 9.)
        m.add_member([m.add_line(a, b)], orientation_reference=("vertex", via))
    else:
        m.add_attachment(None, AttachmentKind.VERTEX_ON_FACE, AttachmentTargetKind.FACE,
                         next(iter(m.faces)), ParameterRange.point(0.),
                         (ParameterRange.point(.5), ParameterRange.point(.5)),
                         source_kind="vertex", source_id=via, evidence=AttachmentEvidence.EXACT)
    assert not m.retired_controls
    snap = m.topology_snapshot()
    snap["retired_controls"] = record
    with pytest.raises(GeometryError):
        GeometryModel().restore_topology(snap)


# ---- Codex round 5 on decision 135 (last round of the cap)
@pytest.mark.parametrize("edit", ("move", "remove_child"))
def test_inert_records_are_not_written_so_every_emitted_document_loads(edit):
    m, top, kids, via = _plain_split(.3)
    if edit == "move":
        m.move_point(via, 7., 7., 7.)
    else:
        m.remove_edge(kids[1])
    doc = to_dict(m)
    assert "retired_controls" not in doc
    assert from_dict(doc).vertex_role(via) is not VertexRole.RETIRED_CONTROL


@pytest.mark.parametrize("breakage", ("empty_history", "zero_id"))
def test_restore_enforces_structural_provenance(breakage):
    m, top, kids, via = _plain_split()
    snap = m.topology_snapshot()
    if breakage == "empty_history":
        snap["replacement_history"] = {**snap["replacement_history"], EntityRef("edge", top): ()}
    else:
        snap["retired_controls"] = {via: (0,)}
    with pytest.raises(GeometryError):
        GeometryModel().restore_topology(snap)
