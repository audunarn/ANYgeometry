"""Source lineage of a prepared clone across an applied intersection plan that leaves every face as it was."""
from dataclasses import replace
import gc

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, CurvilinearMaterialCell, EntityRef, GeometryError, GeometryModel, IntersectionBatchPolicy, Plane, CoonsSurface, Cylinder,
    apply_intersections, clone_prepared_geometry, declare_prepared_sheet, plan_intersections,
    query_material_surface_regions, query_prepared_material_boundary_chords,
    query_prepared_material_source_transfer, from_dict, to_dict, validate_prepared_material_curvilinear_cells,
    validate_prepared_material_source_transfer_binding)
from anygeometry import prepared_material_source_transfer as transfer
from anygeometry.curves import LineRange
from anygeometry.existing_material_preparation import is_existing_plan
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.structural import AttachmentKind

CORNERS = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
REFUSAL = 'no current authenticated immediate source/clone lineage'
POLICY = IntersectionBatchPolicy()


def nurbs_plate(*, member=True):
    """A twisted bilinear plate in one sheet, with a member on its first edge."""
    line = (0., 0., 1., 1.)
    support = NurbsSurface(1, 1, line, line, (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., .1))))
    model = GeometryModel()
    curves = [CurveOnSurface(support, NurbsCurve(1, line, (CORNERS[i], CORNERS[(i + 1) % 4]))) for i in range(4)]
    points = [model.add_point(*curve.exact_point(0)) for curve in curves]
    edges = [model.add_curve(points[i], points[(i + 1) % 4], curve) for i, curve in enumerate(curves)]
    model.add_sheet((model.add_face(edges, surface=support),))
    if member:
        model.add_member([edges[0]])
    return model


def flat_plate():
    """A plane plate: the family a new preparation epoch supports."""
    model = GeometryModel()
    points = [model.add_point(x, y, 0.) for x, y in CORNERS]
    edges = [model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
    model.add_sheet((model.add_face(edges, surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))),))
    model.add_member([edges[0]])
    return model


def cone_panel(model):
    """A quarter of a cone frustum, away from the plate, in its own sheet."""
    from math import pi, sqrt
    from anygeometry import Cone
    rows = [[model.add_point(10. + r * x, r * y, z) for x, y in ((1., 0.), (sqrt(.5), sqrt(.5)), (0., 1.))]
            for r, z in ((1., 0.), (.5, 1.))]
    (a, b, c), (d, e, f) = rows
    edges = [model.add_arc(a, b, c), model.add_line(c, f), model.add_arc(f, e, d), model.add_line(d, a)]
    support = Cone((10., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., .5, 1., 0., pi / 2)
    model.add_sheet((model.add_face(edges, surface=support),))


def extrusion_panel(model):
    """A cubic Bezier directrix extruded along z, away from the plate, in its own sheet."""
    from anygeometry import ExtrudedSurface
    from anygeometry.extrusions import BezierDirectrix
    controls = ((10., 0., 0.), (11., 1., 0.), (12., 1., 0.), (13., 0., 0.))
    low, high = [[model.add_point(x, y, z) for x, y, _ in controls] for z in (0., 1.)]
    edges = [model.add_spline(low[0], low[1:3], low[3]), model.add_line(low[3], high[3]),
             model.add_spline(high[3], high[2:0:-1], high[0]), model.add_line(high[0], low[0])]
    support = ExtrudedSurface(BezierDirectrix(controls), (0., 0., 1.))
    model.add_sheet((model.add_face(edges, surface=support),))


def member_line(model, start, end):
    return model.add_member([model.add_line(model.add_point(*start), model.add_point(*end))])


def planned(model, policy=POLICY):
    operands = ([model.handle('face', face) for face in sorted(model.faces)]
                + [model.handle('member', member) for member in sorted(model.members)])
    return plan_intersections(model, operands, policy=policy)


def applied(model, policy=POLICY):
    return apply_intersections(model, planned(model, policy), policy=policy)


def cell_receipt(prepared, face=None):
    """Cells of a convex plate: one quadrilateral, or triangles around the first corner."""
    face = min(prepared.faces) if face is None else face
    uses = prepared.faces[face].loop
    regions = query_material_surface_regions(prepared, [face])
    chords = query_prepared_material_boundary_chords(prepared, regions,
        tuple((prepared.handle('edge', use.edge), 0., 1.) for use in uses), chord_error=.01)
    xyz = tuple(tuple(float(x) for x in prepared.vertex_position(
        prepared.edges[use.edge].start if use.forward else prepared.edges[use.edge].end)) for use in uses)
    chord = {row.edge.id: i for i, row in enumerate(chords.intervals)}
    uv = tuple(row.uv[0 if use.forward else 1] for use in uses
               for row in chords.intervals[chord[use.edge]].occurrences if row.face.id == face)
    corners = [(0, 1, 2, 3)] if len(uses) == 4 else [(0, i, i + 1) for i in range(1, len(uses) - 1)]
    cells = tuple(CurvilinearMaterialCell(prepared.handle('face', face), cell, tuple(uv[i] for i in cell),
        tuple(xyz[i] for i in cell), tuple((k, chord[uses[i].edge], uses[i].forward) for k, i in enumerate(cell)
                                           if cell[(k + 1) % len(cell)] == (i + 1) % len(uses))) for cell in corners)
    return validate_prepared_material_curvilinear_cells(prepared, regions, chords, cells, surface_error=.001)


def assert_transfers(source, prepared):
    receipt = cell_receipt(prepared)
    result = query_prepared_material_source_transfer(source, prepared, (receipt,))
    validate_prepared_material_source_transfer_binding(source, prepared, result, cell_receipts=(receipt,))
    assert result.source_cells[0].face.model_id == source.model_id
    assert result.source_cells[0].xyz == receipt.cells[0].xyz
    assert sorted(row[0].id if hasattr(row[0], 'id') else row[0] for row in result.edge_parameter_maps) == sorted(
        use.edge for use in prepared.faces[min(prepared.faces)].loop)
    assert all(row[2:] == (0, 1) for row in result.edge_parameter_maps)


def assert_refused(source, prepared, links):
    """The stale routes are left alone, bound to a state the clone no longer has."""
    assert transfer._LINKS.get(prepared) is links
    assert all(row[2] != transfer._state(prepared) for row in links)
    with pytest.raises(GeometryError, match=REFUSAL):
        query_prepared_material_source_transfer(source, prepared, (cell_receipt(prepared),))


def test_member_on_a_nurbs_plate_edge_keeps_the_source_transfer():
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    before, faces = to_dict(source), to_dict(prepared)['faces']
    result = applied(prepared)
    assert not result.reused
    assert [item.kind for item in prepared.attachments.values()] == [AttachmentKind.MEMBER_ON_FACE_BOUNDARY]
    assert to_dict(prepared)['faces'] == faces and to_dict(source) == before
    assert_transfers(source, prepared)


def test_every_current_ancestor_is_carried_and_a_changed_one_is_not():
    first = nurbs_plate()
    second = clone_prepared_geometry(first)
    third, fourth = clone_prepared_geometry(second), clone_prepared_geometry(second)
    applied(third)
    assert [row[0]() for row in transfer._LINKS[third]] == [second, first]
    assert_transfers(second, third)
    assert_transfers(first, third)
    first.add_point(5., 5., 5.)
    applied(fourth)
    assert [row[0]() for row in transfer._LINKS[fourth]] == [second]
    assert_transfers(second, fourth)
    with pytest.raises(GeometryError, match=REFUSAL):
        query_prepared_material_source_transfer(first, fourth, (cell_receipt(fourth),))


def test_another_face_without_a_source_chart_does_not_lose_the_lineage():
    """A clone gives the lineage to every face; a cylinder has no qualified source chart of its own."""
    from test_cylinder_ruling_batch import panel
    source = nurbs_plate()
    support, loop = panel(source, (10., 0., 0.), (3., 4.))
    source.add_sheet((source.add_face_from_loop(loop, surface=support),))
    prepared = clone_prepared_geometry(source)
    applied(prepared)
    assert_transfers(source, prepared)


def test_a_split_edge_loses_its_route():
    source = nurbs_plate()
    member_line(source, (3., 0., 0.), (3., 2., 0.))
    member_line(source, (2., 1., 0.), (4., 1., 0.))
    prepared = clone_prepared_geometry(source)
    applied(prepared)
    kept = {row[0] for row in transfer._LINKS[prepared][0][4]}
    same = {edge for edge in source.edges if edge in prepared.edges
            and transfer._edge_definition(source, edge) == transfer._edge_definition(prepared, edge)}
    assert kept == same and set(source.edges) - kept and set(prepared.edges) - kept
    assert_transfers(source, prepared)


def test_a_surviving_edge_with_another_definition_loses_its_route():
    source = nurbs_plate()
    start, end = source.add_point(3., 0., 0.), source.add_point(3., 2., 0.)
    edge = source.add_line(start, end)
    prepared = clone_prepared_geometry(source)
    candidate = prepared.clone(preserve_identity=True)
    candidate.add_point(5., 5., 5.)
    candidate._edges[edge] = replace(candidate.edges[edge], curve=LineRange((3., 0., 0.), (3., 2., 0.)))
    old, routes, owners = transfer._prepare_unchanged_face_lineage(prepared, candidate)
    assert old is transfer._LINKS[prepared] and owners == (source,) and edge in candidate.edges
    assert {row[0] for row in routes[0][4]} == set(source.edges) - {edge}


def test_an_unusable_ancestor_does_not_take_a_current_route_with_it():
    root = nurbs_plate()
    middle = clone_prepared_geometry(root)
    busy, edited = clone_prepared_geometry(middle), clone_prepared_geometry(middle)
    with root.transaction():
        applied(busy)
        assert [row[0]() for row in transfer._LINKS[busy]] == [middle]
    assert_transfers(middle, busy)
    edited.add_change_hook(lambda change: root.add_point(7., 7., 7.))
    applied(edited)
    assert [row[0]() for row in transfer._LINKS[edited]] == [middle]
    assert_transfers(middle, edited)


@pytest.mark.parametrize('when', ('before', 'hook', 'revision'))
def test_a_damaged_source_does_not_stop_the_application(when):
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    plan = planned(prepared)
    def damage(change=None):
        if when == 'revision':
            del source._revision
            return
        cyclic = []
        cyclic.append(cyclic)
        object.__setattr__(next(iter(source.faces.values())), 'metadata', {'cycle': cyclic})
    if when != 'hook':
        damage()
    else:
        prepared.add_change_hook(damage)
    assert not apply_intersections(prepared, plan, policy=POLICY).reused
    assert prepared.attachments and transfer._LINKS[prepared] is links
    assert links[0][2] != transfer._state(prepared)


@pytest.mark.parametrize('panel', (cone_panel, extrusion_panel))
def test_a_support_without_a_complete_native_definition_keeps_the_refusal(panel):
    """The state binds neither the evaluated basis of a cone nor the chart origin of an extrusion's directrix, so an
    unchanged source cannot be shown."""
    source = nurbs_plate()
    panel(source)
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    applied(prepared)
    assert_refused(source, prepared, links)


def test_an_incompletely_bound_face_of_an_ancestor_alone_ends_that_route():
    """The closure leaves the cone of its source behind; its own route is complete."""
    from anygeometry import extract_model_closure
    from anygeometry.closure_source import qualify_model_closure_source
    source = nurbs_plate()
    cone_panel(source)
    member, plate = min(source.members), min(source.faces)
    closure = extract_model_closure(source, [source.handle('face', plate), source.handle('member', member)],
                                    include_features=False)
    qualify_model_closure_source(source, closure)
    work = closure.working_model
    assert len(work.faces) == 1 and work.members
    prepared = clone_prepared_geometry(work)
    assert [row[0]() for row in transfer._LINKS[prepared]] == [work, source]
    applied(prepared)
    assert [row[0]() for row in transfer._LINKS[prepared]] == [work]
    assert_transfers(work, prepared)


def test_an_application_without_a_change_leaves_the_lineage_object():
    source = nurbs_plate(member=False)
    prepared = clone_prepared_geometry(source)
    links, revision = transfer._LINKS[prepared], prepared.revision
    plan = plan_intersections(prepared, [prepared.handle('face', face) for face in prepared.faces], policy=POLICY)
    apply_intersections(prepared, plan, policy=POLICY)
    assert prepared.revision == revision and transfer._LINKS[prepared] is links
    assert transfer._EXACT_CLONES[prepared] is links
    assert_transfers(source, prepared)


def test_a_repeated_application_keeps_the_carried_lineage():
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    plan = planned(prepared)
    apply_intersections(prepared, plan, policy=POLICY)
    links = transfer._LINKS[prepared]
    assert apply_intersections(prepared, plan, policy=POLICY).reused
    assert transfer._LINKS[prepared] is links
    assert_transfers(source, prepared)
    with pytest.raises(GeometryError, match='exact clone'):
        declare_prepared_sheet(prepared, list(prepared.faces), source=source)


@pytest.mark.parametrize('case', ('split_face', 'split_edge'))
def test_a_plan_that_changes_a_face_keeps_the_refusal(case):
    source = flat_plate()
    if case == 'split_face':
        points = [source.add_point(.5, y, z) for y, z in ((-.5, -.5), (1.5, -.5), (1.5, .5), (-.5, .5))]
        source.add_sheet((source.add_face([source.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]),))
    else:
        member_line(source, (1., .25, 0.), (1., .75, 0.))       # inside the edge x = 1
    prepared = clone_prepared_geometry(source)
    links, faces = transfer._LINKS[prepared], to_dict(prepared)['faces']
    applied(prepared)
    assert to_dict(prepared)['faces'] != faces
    if case == 'split_edge':
        assert set(prepared.faces) == set(source.faces) and len(next(iter(prepared.faces.values())).loop) == 6
    assert_refused(source, prepared, links)


def test_a_plan_that_takes_the_seam_tag_from_a_face_edge_keeps_the_refusal():
    """The tag decides whether two faces are one material region; the edge record does not hold it."""
    source = GeometryModel()
    a, b, c, d, e, f = (source.add_point(*xyz) for xyz in (
        (0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (1., 0., 1.), (0., 0., 1.)))
    shared = source.add_line(a, b)
    source.add_face([shared, source.add_line(b, c), source.add_line(c, d), source.add_line(d, a)],
                    surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    source.add_face([shared, source.add_line(b, e), source.add_line(e, f), source.add_line(f, a)],
                    surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)))
    source.tag(EntityRef('edge', shared), 'intersection_decomposition_seam')
    prepared = clone_prepared_geometry(source)
    links, faces, edges = transfer._LINKS[prepared], to_dict(prepared)['faces'], to_dict(prepared)['edges']
    applied(prepared, IntersectionBatchPolicy(intent=ConnectionIntent.IMPRINT))
    assert to_dict(prepared)['faces'] == faces and to_dict(prepared)['edges'] == edges
    assert not prepared.tags_for(EntityRef('edge', shared))
    assert_refused(source, prepared, links)


def tag_start(model, member):
    edge = model.member_edge_uses[model.members[member].edge_use_ids[0]].edge_id
    model.tag(EntityRef('vertex', model.edges[edge].start), 'mark')


@pytest.mark.parametrize('plate', (nurbs_plate, flat_plate))
def test_a_tag_that_moves_between_member_points_keeps_the_source_transfer(plate):
    source = plate()
    member_line(source, (5., 0., 0.), (5., 1., 0.))
    tag_start(source, member_line(source, (5., 0., 0.), (6., 0., 0.)))
    prepared = clone_prepared_geometry(source)
    applied(prepared)
    assert len(prepared.vertices) == len(source.vertices) - 1
    (reference, tags), = prepared.tags.items()
    assert tags and tuple(prepared.vertex_position(reference.id)) == (5., 0., 0.) and reference not in source.tags
    assert_transfers(source, prepared)


def test_a_tag_that_moves_to_a_plate_corner_keeps_the_refusal():
    source = flat_plate()
    tag_start(source, member_line(source, (0., 0., 0.), (-1., 0., 0.)))
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    applied(prepared)
    assert len(prepared.vertices) == len(source.vertices) - 1
    corner = prepared.edges[prepared.faces[min(prepared.faces)].loop[0].edge].start
    assert tuple(prepared.vertex_position(corner)) == (0., 0., 0.)
    assert [reference.id for reference in prepared.tags] == [corner]
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('label', (None, 'tag', 'group'))
@pytest.mark.parametrize('intent', (ConnectionIntent.CONNECT, ConnectionIntent.IMPRINT))
def test_a_label_that_moves_to_an_interior_edge_keeps_the_refusal(label, intent):
    """A member on a second copy of an edge inside the plate: the plan puts it on the plate's own edge."""
    from test_interior_edges import _add_cap
    from test_r4_cylinder_ordering import _plate, _sector
    source, side = _sector(native_end_offsets=(0, 2**-34))
    interior, _ = _add_cap(source, side, _plate(source, 1))
    own = source.edges[interior]
    copy = source.add_curve(own.start, own.end, own.curve)
    member = source.add_member([copy])
    if label == 'tag':
        source.tag(EntityRef('edge', copy), 'mark')
    elif label == 'group':
        source.add_to_group('mark', [EntityRef('edge', copy)])
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    policy = IntersectionBatchPolicy(intent)
    plan = plan_intersections(prepared, [prepared.handle('member', member)], policy=policy)
    apply_intersections(prepared, plan, policy=policy)
    assert copy not in prepared.edges and interior in prepared.interior_edges
    marked = set(prepared.groups.get('mark', ())) | {ref for ref, tags in prepared.tags.items() if 'mark' in tags}
    assert marked == ({EntityRef('edge', interior)} if label else set())
    assert (transfer._LINKS[prepared] is links) is (label is not None)


@pytest.mark.parametrize('label', (None, 'tag', 'group'))
@pytest.mark.parametrize('side', ('arc', 'spline'))
def test_a_label_that_moves_to_a_control_point_of_the_rim_keeps_the_refusal(side, label):
    """Two members meet at the point that shapes a curved side; the plan merges their ends."""
    source = GeometryModel()
    points = [source.add_point(x, y, 0.) for x, y in CORNERS]
    control = source.add_point(.5, -.25, 0.)
    curved = (source.add_arc(points[0], control, points[1]) if side == 'arc'
              else source.add_spline(points[0], [control], points[1]))
    edges = [curved, *(source.add_line(points[i], points[(i + 1) % 4]) for i in (1, 2, 3))]
    source.add_sheet((source.add_face(edges, surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))),))
    source.add_member([source.add_line(control, source.add_point(.5, -1., 0.))])
    second = member_line(source, (.5, -.25, 0.), (1., -1., 0.))
    if label == 'tag':
        tag_start(source, second)
    elif label == 'group':
        edge = source.member_edge_uses[source.members[second].edge_use_ids[0]].edge_id
        source.add_to_group('mark', [EntityRef('vertex', source.edges[edge].start)])
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    plan = plan_intersections(prepared, [prepared.handle('member', member) for member in prepared.members], policy=POLICY)
    apply_intersections(prepared, plan, policy=POLICY)
    assert len(prepared.vertices) == len(source.vertices) - 1
    marked = set(prepared.groups.get('mark', ())) | {ref for ref, tags in prepared.tags.items() if 'mark' in tags}
    assert marked == ({EntityRef('vertex', control)} if label else set())
    assert (transfer._LINKS[prepared] is links) is (label is not None)


def test_a_group_of_a_retired_point_that_moves_to_a_plate_corner_keeps_the_refusal():
    """A stored group may name a point that is gone; it then holds the point that replaced it."""
    source = flat_plate()
    member = member_line(source, (0., 0., 0.), (-1., 0., 0.))
    edge = source.member_edge_uses[source.members[member].edge_use_ids[0]].edge_id
    retired = EntityRef('vertex', source.add_point(7., 7., 7.))
    with source.transaction():
        source.add_to_group('mark', [retired])
        source._delete_entity('vertex', retired.id)
        source.record_replacement(retired, (EntityRef('vertex', source.edges[edge].start),))
    source._groups['mark'] = {retired}
    source = from_dict(to_dict(source))
    assert set(source.groups['mark']) == {retired}
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    applied(prepared)
    assert len(prepared.vertices) == len(source.vertices) - 1
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('changed', ('source', 'clone', 'collected'))
def test_a_changed_operand_keeps_the_refusal(changed):
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    if changed == 'collected':
        del source
        gc.collect()
        assert links[0][0]() is None
        source = nurbs_plate()
    else:
        (source if changed == 'source' else prepared).add_point(5., 5., 5.)
    applied(prepared)
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('target', ('source', 'clone'))
def test_an_equal_revision_edit_keeps_the_refusal(target):
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    model = source if target == 'source' else prepared
    vertex = model.add_point(5., 5., 5.)
    model._revision -= 1                    # stored data that no longer belongs to its revision
    assert vertex in model.vertices and model.revision == links[0][1 if target == 'source' else 2][0]
    applied(prepared)
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('changed', ('vertex', 'interior', 'native', 'face', 'boundary', 'tag', 'group', 'sheet'))
def test_the_staging_compares_complete_definitions(changed):
    """What no plan does today, straight at the staging function."""
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    candidate = prepared.clone(preserve_identity=True)
    candidate.add_point(5., 5., 5.)
    assert transfer._prepare_unchanged_face_lineage(prepared, candidate) is not None
    face, edge = next(iter(candidate.faces.values())), min(candidate.edges)
    if changed == 'vertex':
        vertex = candidate.edges[edge].start
        candidate._vertices[vertex] = replace(candidate.vertices[vertex], position=(1e-12, 0., 0.))
    elif changed == 'interior':
        candidate._interior_edges[edge] = replace(candidate.edges[edge])
    elif changed == 'native':
        controls = (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., .2)))
        candidate._faces[face.id] = replace(face, surface=replace(face.surface, controls=controls))
    elif changed == 'tag':
        candidate.tag(EntityRef('face', face.id), 'changed')
    elif changed == 'group':
        candidate.add_to_group('changed', [EntityRef('vertex', candidate.edges[edge].start)])
    elif changed == 'sheet':
        sheet = next(iter(candidate.sheets))
        candidate._sheets[sheet] = replace(candidate.sheets[sheet], name='changed')
    elif changed == 'face':
        candidate._faces[face.id] = replace(face, metadata={'changed': 1})
    else:
        curve = candidate.edges[edge].curve
        candidate._edges[edge] = replace(candidate.edges[edge], curve=LineRange((0., 0., 0.), (1., 0., 0.)))
        assert type(curve) is CurveOnSurface
    assert transfer._prepare_unchanged_face_lineage(prepared, candidate) is None


@pytest.mark.parametrize('side', ('source', 'candidate'))
def test_an_edge_definition_that_the_document_leaves_out_is_compared(side):
    """A stored reversal is part of an elliptic arc and not of its record in the document."""
    source = nurbs_plate()
    curve = EllipticArc((3., 0., 0.), (1., 0., 0.), (0., .5, 0.), 0., 1.).subcurve(1., 0.)
    assert curve.reversal_of is not None
    edge = source.add_curve(source.add_point(*curve.evaluate(0.)), source.add_point(*curve.evaluate(1.)), curve)
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    model = source if side == 'source' else prepared.clone(preserve_identity=True)
    if side == 'candidate':
        model.add_point(5., 5., 5.)
        whole = transfer._prepare_unchanged_face_lineage(prepared, model)[1][0]
        assert edge in {row[0] for row in whole[4]}
    before = transfer._state(model)
    model._edges[edge] = replace(model.edges[edge], curve=replace(curve, reversal_of=None))
    assert transfer._state(model) == before
    if side == 'source':
        applied(prepared)
        assert_refused(source, prepared, links)
    else:
        route = transfer._prepare_unchanged_face_lineage(prepared, model)[1][0]
        assert edge not in {row[0] for row in route[4]} and len(route[4]) == len(source.edges) - 1


@pytest.mark.parametrize('damage', ('intersection curve', 'coons side'))
def test_a_source_changed_outside_its_document_keeps_the_refusal(damage):
    source = nurbs_plate()
    if damage == 'coons side':
        points = [source.add_point(10. + x, y, 0.) for x, y in CORNERS]
        face = source.add_face([source.add_line(points[i], points[(i + 1) % 4]) for i in range(4)])
        source.add_sheet((face,))
    else:
        curve = CylinderIntersectionCurve(Cylinder((10., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 4.),
                                          Cylinder((10., -3., 2.), (0., 1., 0.), (1., 0., 0.), 2., 6.), .3, .6, 1)
        edge = source.add_curve(source.add_point(*curve.evaluate(0.)), source.add_point(*curve.evaluate(1.)), curve)
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    if damage == 'coons side':
        surface = source.faces[face].surface
        assert type(surface) is CoonsSurface
        object.__setattr__(surface, 'right', np.zeros((2, 3)))
    else:
        wrong = replace(curve.first, radial_direction=(2., 0., 0.))
        source._edges[edge] = replace(source.edges[edge], curve=replace(curve, first=wrong))
    assert transfer._state(source) == links[0][1]
    applied(prepared)
    assert_refused(source, prepared, links)


def test_a_refusing_change_hook_does_not_stop_the_lineage():
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    calls = []
    def refuse(change):
        calls.append(change)
        raise RuntimeError('refused by a consumer')
    prepared.add_change_hook(refuse)
    applied(prepared)
    assert len(calls) == 1 and prepared.attachments
    assert_transfers(source, prepared)


@pytest.mark.parametrize('raised', (KeyboardInterrupt, SystemExit))
def test_an_interrupting_change_hook_leaves_the_edit_and_the_refusal(raised):
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    def interrupt(change):
        raise raised()
    prepared.add_change_hook(interrupt)
    with pytest.raises(raised):
        applied(prepared)
    assert prepared.attachments             # a published edit stays, as without lineage
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('edited', ('source', 'lineage'))
def test_a_change_hook_that_edits_keeps_its_own_outcome(edited):
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    other = tuple(list(links))
    def edit(change):
        if edited == 'source':
            source.add_point(7., 7., 7.)
        else:
            transfer._LINKS[prepared] = other
    prepared.add_change_hook(edit)
    result = applied(prepared)
    assert not result.reused and prepared.attachments
    assert_refused(source, prepared, links if edited == 'source' else other)


@pytest.mark.parametrize('epoch', (False, True))
@pytest.mark.parametrize('after', (False, True))
def test_an_interrupted_publication_is_consistent(epoch, after, monkeypatch):
    source = flat_plate()
    prepared = clone_prepared_geometry(source, new_preparation_epoch=epoch)
    links, before = transfer._LINKS[prepared], to_dict(prepared)
    plan = planned(prepared)
    original = transfer._publish_unchanged_face_lineage
    def interrupted(model, staged):
        assert staged is not None
        if after:
            original(model, staged)
            assert transfer._LINKS[prepared] is not links
        raise KeyboardInterrupt
    monkeypatch.setattr(transfer, '_publish_unchanged_face_lineage', interrupted)
    with pytest.raises(KeyboardInterrupt):
        apply_intersections(prepared, plan, policy=POLICY)
    monkeypatch.undo()
    if not epoch:
        assert prepared.attachments         # published without a rollback, as before
        if after:
            assert_transfers(source, prepared)
        else:
            assert_refused(source, prepared, links)
        return
    assert transfer._LINKS[prepared] is links
    assert to_dict(prepared) == before and links[0][2] == transfer._state(prepared)     # rolled back together
    apply_intersections(prepared, plan, policy=POLICY)
    assert links[0][2] != transfer._state(prepared) == transfer._LINKS[prepared][0][2]


def test_an_epoch_application_is_current_for_its_hooks_and_rolls_back_with_a_later_failure(monkeypatch):
    from anygeometry import preparation_epochs
    source = flat_plate()
    prepared = clone_prepared_geometry(source, new_preparation_epoch=True)
    links, before, seen = transfer._LINKS[prepared], to_dict(prepared), []
    prepared.add_change_hook(lambda change: seen.append(
        transfer._LINKS[prepared][0][2] == transfer._state(prepared)))
    plan = planned(prepared)
    def fail(model):
        assert transfer._LINKS[prepared] is not links
        raise RuntimeError('injected')
    monkeypatch.setattr(preparation_epochs, '_consume_epoch', fail)
    with pytest.raises(RuntimeError, match='injected'):
        apply_intersections(prepared, plan, policy=POLICY)
    assert transfer._LINKS[prepared] is links and to_dict(prepared) == before and not seen
    monkeypatch.undo()
    apply_intersections(prepared, plan, policy=POLICY)
    assert seen == [True]
    assert_transfers(source, prepared)


@pytest.mark.parametrize('outcome', ('rolled_back', 'interrupted', 'committed'))
def test_an_application_in_a_callers_transaction(outcome):
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    links, before = transfer._LINKS[prepared], to_dict(prepared)
    plan = planned(prepared)
    raised = {'rolled_back': RuntimeError, 'interrupted': KeyboardInterrupt}.get(outcome)
    if raised is None:
        with prepared.transaction():
            apply_intersections(prepared, plan, policy=POLICY)
        assert prepared.attachments
        assert_refused(source, prepared, links)         # not the owner path: as before
        return
    with pytest.raises(raised):
        with prepared.transaction():
            apply_intersections(prepared, plan, policy=POLICY)
            raise raised()
    assert to_dict(prepared) == before and transfer._LINKS[prepared] is links
    apply_intersections(prepared, plan, policy=POLICY)
    assert_transfers(source, prepared)


def test_a_cancelled_application_leaves_clone_and_lineage():
    source = nurbs_plate()
    prepared = clone_prepared_geometry(source)
    links, before = transfer._LINKS[prepared], to_dict(prepared)
    plan = planned(prepared)
    with pytest.raises(GeometryError, match='cancelled'):
        apply_intersections(prepared, plan, policy=IntersectionBatchPolicy(cancellation_check=lambda: True))
    assert to_dict(prepared) == before and transfer._LINKS[prepared] is links
    assert_transfers(source, prepared)


def test_a_model_without_lineage_is_not_read_and_gets_the_same_result(monkeypatch):
    source = nurbs_plate()
    ordinary = source.clone(preserve_identity=True)
    prepared = clone_prepared_geometry(source)
    applied(prepared)
    def unread(model):
        raise AssertionError('an ordinary model has no lineage state')
    monkeypatch.setattr(transfer, '_state', unread)
    applied(ordinary)
    monkeypatch.undo()
    assert transfer._LINKS.get(ordinary) is None
    first, second = to_dict(ordinary), to_dict(prepared)
    assert all(first[name] == second[name] for name in first if name not in ('model_id', 'checksum'))


def adjacent_plates():
    """Two halves of one flat NURBS plate that share the edge between them, in one sheet."""
    line = (0., 0., 1., 1.)
    support = NurbsSurface(1, 1, line, line, (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))))
    model, points, edges, faces = GeometryModel(), {}, {}, []
    def side(first, second):
        for uv in (first, second):
            if uv not in points:
                points[uv] = model.add_point(*map(float, support.exact_point(*uv)))
        if (first, second) not in edges:
            edges[first, second] = model.add_curve(points[first], points[second],
                CurveOnSurface(support, NurbsCurve(1, line, (first, second))))
        return edges[first, second]
    for low, high in ((0., .5), (.5, 1.)):
        faces.append(model.add_face([side((low, 0.), (high, 0.)), side((high, 0.), (high, 1.)),
                                     side((low, 1.), (high, 1.)), side((low, 0.), (low, 1.))], surface=support))
    model.add_sheet(tuple(faces))
    return model


def test_an_ancestor_in_a_transaction_does_not_stop_an_existing_material_apply():
    root = adjacent_plates()
    middle = clone_prepared_geometry(root)
    prepared = clone_prepared_geometry(middle)
    plan = planned(prepared)
    assert is_existing_plan(plan)
    with root.transaction():
        assert apply_intersections(prepared, plan, policy=POLICY).reused
    # The other route stays; the one from the open source was dropped, also after its transaction ended.
    assert [row[0]() for row in transfer._LINKS[prepared]] == [middle]
    receipt = cell_receipt(prepared)
    query_prepared_material_source_transfer(middle, prepared, (receipt,))
    with pytest.raises(GeometryError, match=REFUSAL):
        query_prepared_material_source_transfer(root, prepared, (receipt,))


def test_a_source_in_a_transaction_does_not_stop_an_existing_material_apply():
    source = adjacent_plates()
    prepared = clone_prepared_geometry(source)
    plan = planned(prepared)
    with source.transaction():
        source.add_point(7., 7., 7.)
        assert apply_intersections(prepared, plan, policy=POLICY).reused
        with pytest.raises(GeometryError):
            query_prepared_material_source_transfer(source, prepared, (cell_receipt(prepared),))
    with pytest.raises(GeometryError, match=REFUSAL):
        query_prepared_material_source_transfer(source, prepared, (cell_receipt(prepared),))


@pytest.mark.parametrize('plate, epoch', ((nurbs_plate, False), (flat_plate, False), (flat_plate, True)))
def test_a_source_in_a_transaction_does_not_stop_a_clone_of_its_clone(plate, epoch):
    source = plate()
    prepared = clone_prepared_geometry(source, new_preparation_epoch=epoch)
    applied(prepared)                            # the carried route is current
    assert_transfers(source, prepared)
    with source.transaction():
        again = clone_prepared_geometry(prepared)
    assert [row[0]() for row in transfer._LINKS[again]] == [prepared]
    assert_transfers(prepared, again)
    with pytest.raises(GeometryError, match=REFUSAL):
        query_prepared_material_source_transfer(source, again, (cell_receipt(again),))
    assert_transfers(source, prepared)           # the clone's own route was not touched
    assert_transfers(source, clone_prepared_geometry(prepared))


def test_a_damaged_ancestor_still_stops_a_clone_and_an_existing_material_apply():
    source = adjacent_plates()
    prepared = clone_prepared_geometry(source)
    plan = planned(prepared)
    cyclic = []
    cyclic.append(cyclic)
    object.__setattr__(next(iter(source.faces.values())), 'metadata', {'cycle': cyclic})
    with pytest.raises((GeometryError, RecursionError)):
        clone_prepared_geometry(prepared)
    with pytest.raises((GeometryError, RecursionError)):
        apply_intersections(prepared, plan, policy=POLICY)


def retired_label(model, kind, replacement, name):
    """Store a tag on a point or edge that is gone and that resolves to ``replacement``; return the reloaded model.

    The live entity keeps its own tags only: recording a replacement would copy the retired tag onto it."""
    live = EntityRef(kind, replacement)
    own = set(model.tags.get(live, ()))
    point = model.add_point(7., 7., 7.)
    identifier = point if kind == 'vertex' else model.add_line(point, model.add_point(8., 7., 7.))
    retired = EntityRef(kind, identifier)
    with model.transaction():
        model.tag(retired, name)
        stored = set(model.tags[retired])
        model._delete_entity(kind, identifier)
        model.record_replacement(retired, (live,))
    model._tags[retired] = stored
    model._tags.pop(live, None)
    if own:
        model._tags[live] = own
    model = from_dict(to_dict(model))
    assert set(model.tags[retired]) == {name} and model.resolve_ref(retired) == (live,)
    assert set(model.tags.get(live, ())) == own
    return model


def seamed_faces():
    """Two plane faces on one shared edge that carries the seam tag."""
    model = GeometryModel()
    a, b, c, d, e, f = (model.add_point(*xyz) for xyz in (
        (0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (1., 0., 1.), (0., 0., 1.)))
    shared = model.add_line(a, b)
    model.add_face([shared, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)],
                   surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    model.add_face([shared, model.add_line(b, e), model.add_line(e, f), model.add_line(f, a)],
                   surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.)))
    model.tag(EntityRef('edge', shared), 'intersection_decomposition_seam')
    return model, shared


def test_a_retired_tag_does_not_hide_that_a_plan_takes_the_seam_tag_from_a_face_edge():
    source, shared = seamed_faces()
    source = retired_label(source, 'edge', shared, 'intersection_decomposition_seam')
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    applied(prepared, IntersectionBatchPolicy(intent=ConnectionIntent.IMPRINT))
    assert not prepared.tags_for(EntityRef('edge', shared))
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('retired', (False, True))
def test_a_retired_tag_does_not_hide_a_tag_that_moves_to_a_rim_edge(retired):
    """A member on a second copy of a plate edge: the plan puts it, and its tag, on the plate's own edge."""
    source = flat_plate()
    own_id = next(iter(source.faces.values())).loop[1].edge
    own = source.edges[own_id]
    copy = source.add_line(own.start, own.end)
    member = source.add_member([copy])
    source.tag(EntityRef('edge', copy), 'mark')
    if retired:
        source = retired_label(source, 'edge', own_id, 'mark')
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    plan = plan_intersections(prepared, [prepared.handle('member', member)], policy=POLICY)
    apply_intersections(prepared, plan, policy=POLICY)
    assert copy not in prepared.edges and 'mark' in prepared.tags_for(EntityRef('edge', own_id))
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('retired', (False, True))
def test_a_retired_tag_does_not_hide_a_tag_that_moves_to_a_corner(retired):
    source = flat_plate()
    tag_start(source, member_line(source, (0., 0., 0.), (-1., 0., 0.)))
    corner = source.edges[next(iter(source.faces.values())).loop[0].edge].start
    assert tuple(source.vertex_position(corner)) == (0., 0., 0.)
    if retired:
        source = retired_label(source, 'vertex', corner, 'mark')
    prepared = clone_prepared_geometry(source)
    links = transfer._LINKS[prepared]
    applied(prepared)
    assert 'mark' in prepared.tags_for(EntityRef('vertex', corner))
    assert_refused(source, prepared, links)


@pytest.mark.parametrize('kind', ('vertex', 'edge'))
def test_a_retired_tag_on_an_unchanged_entity_keeps_the_source_transfer(kind):
    source = nurbs_plate()
    face = next(iter(source.faces.values()))
    own = face.loop[0].edge
    target = own if kind == 'edge' else source.edges[own].start
    source.tag(EntityRef(kind, target), 'mark')
    source = retired_label(source, kind, target, 'mark')
    prepared = clone_prepared_geometry(source)
    assert not applied(prepared).reused
    assert_transfers(source, prepared)
