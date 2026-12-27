"""What the rest of the kernel does with a face trimmed by surface intersection curves (N4b).

The rule is refusal: a public function that is in none of the tables below must refuse such a face, so a function that is
added later, or was forgotten, fails here. Every call is made twice, on such a face and on its twin, the same NURBS sheet with a
straight chart edge in place of the curve: the twin shows that the arguments ask something that is answered for other faces.
"""
import ast
from fractions import Fraction as Q
import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest

import anygeometry
from _curve_face_cases import LEFT, RIGHT, SHEET, SHEET2, Builder, height, parabola, scalar_circle, scalar_parabola
from anygeometry import (ConnectivityPolicy, GeometryError, GeometryModel, IntersectionBatchPolicy, IntersectionKind, Plane,
                         SheetTopologyPolicy, apply_intersections, clone_prepared_geometry, editing, from_dict, has_current_intersection_preparation,
                         measure, plan_intersections, query_intersection, query_material_surface_regions,
                         query_same_support_material_disjoint_interiors, query_trimmed_surface_charts, reverse_edge, strict_audit,
                         survey_intersections, to_dict, trim_face)
from anygeometry.automation.selection import describe_entities, describe_model, summarize_entity
from anygeometry.cleaner import review_geometry
from anygeometry.cleaner_diagnostics import diagnose_geometry
from anygeometry.display_tessellation import DisplayTolerance, face_display_mesh
from anygeometry.entities import OrientedEdge
from anygeometry.face_moments import Frame, face_moments
from anygeometry.hydrostatics import hydrostatics
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_curve_faces import CurveTrimmedFaceUnavailable, curve_trimmed_face_contains, is_curve_trimmed_face
from anygeometry.section_audit import edge_face, face_face, vertex_face
from anygeometry.shell_volume import closed_shell, enclosed_volume
from anygeometry.source_cell_complex import _boundary_proof
from anygeometry.volume_cut import BoxVolume, plan_volume_cut

UNAVAILABLE = 'is not available yet for a face trimmed by surface intersection curves'


def add_face(model, curved, surface=SHEET, make=parabola):
    """The part of the sheet below the parabola, or below its chord."""
    made = Builder(surface, model)
    a, b = tuple(map(float, LEFT)), tuple(map(float, RIGHT))
    first = made.curve(make(), b, a) if curved else made.edge(b, a)
    return made.face([first, *made.chain(a, (0., 0.), (1., 0.), b)])


def points(model, *places):
    return [model.add_point(*map(float, place)) for place in places]


def crossing_plate(model, x=.5):
    return model.add_plate(points(model, (x, -1, -1), (x, 1, -1), (x, 1, 1), (x, -1, 1)))


class Case:
    def __init__(self, curved):
        self.model = model = GeometryModel()
        self.face = add_face(model, curved)
        self.plate = crossing_plate(model)
        self.line = model.add_line(*points(model, (.3, .1, -1), (.3, .1, 1)))
        self.member = model.add_member([self.line])
        self.sheet = model.add_sheet([self.plate])
        model.add_to_group('faces', [model.entity_ref('face', self.face)])
        assert is_curve_trimmed_face(model, model.faces[self.face]) is curved

    def arguments(self):
        """A copy of the model, and a value for each parameter name: always the face where a face is asked for."""
        model = self.model.clone(preserve_identity=True)
        face, plate = self.face, self.plate
        record = model.faces[face]
        curve = record.loop[0].edge
        ref, handle = model.entity_ref('face', face), model.handle('face', face)
        up = [[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., 1.], [0, 0, 0, 1.]]
        corner, other = (model.oriented_start_vertex(record.loop[k]) for k in (2, 0))
        values = dict.fromkeys(('model', 'geometry', 'source', 'prepared'), model)
        values.update(dict.fromkeys(('face_id', 'face', 'first_face', 'authored_face_id', 'entity_id', 'identifier', 'target_id'),
                                    face))
        values.update(dict.fromkeys(('edge_id', 'current_edge_id', 'current_joint_edge_id'), curve))
        values.update(dict.fromkeys(('face_ids', 'authored_face_ids'), [face]))
        values.update(dict.fromkeys(('faces', 'face_uses', 'handles'), [handle]))
        values.update(dict.fromkeys(('handle', 'first', 'result_or_first'), handle))
        values.update(
            destination=GeometryModel(), second_face=plate, second=model.handle('face', plate), references=[ref], reference=ref,
            reference_face_use=handle, operands=[handle, model.handle('face', plate)], edge=model.handle('edge', curve),
            edge_ids=[curve], vertex_id=other, vertex_ids=[other], member_id=self.member, sheet_id=self.sheet, kind='face',
            target_kind='face', expected_revision=model.revision, change_set=model.last_change_set, name='faces',
            point=(.5, .1, 0.), points=[(.5, .1, 0.)], xyz=[(.5, .1, 0.)], uv=[(.5, .1)], u=.5, v=.1, parameters=[.25, .5],
            t=.5, parameter=.5, tolerance=1e-6, vector=(0, 0, 1.), vectors=[(0, 0, 1.)], axis_point=(0, 0, 0),
            axis_direction=(0, 0, 1.), angle=.3, angle_step=.3, count=2, matrix=np.eye(4), affine=up, transforms=[up],
            direction=(0, 0, 1.), spacing=1., directions=[(0, 0, 1.), (0, 1., 0)], spacings=[1., 2.], counts=[2, 2],
            plane=Plane((.4, 0, 0), (0, 1, 0), (0, 0, 1)), plane_point=(0, 0, 3.), plane_normal=(0, 0, 1.),
            line_point_value=(.5, .1, -1), line_direction=(0, 0, 1.), keys=[('face', face)], key=('face', face),
            lower=(0, 0, -.1), upper=(1, 1, .1), metadata={'a': 1}, corners=(0, 1, 2, 3), surface=record.surface,
            parameterization=None, oriented=record.loop[0], loop=record.loop, side=record.loop[:1], centre=(.5, .1, 0.),
            radius=.02, axis=0, fraction=.5, start_vertex=corner, end_vertex=other, cuts=[(corner, other)], x=2., y=2., z=2.,
            state=model.id_state(), snapshot=model.topology_snapshot(), definition=None, wire_edges=(), inner_loops=())
        return model, values


@pytest.fixture(scope='module')
def cases():
    return Case(False), Case(True)


# ------------------------------------------------------------------ every public function

PUBLIC = {name: getattr(anygeometry, name) for name in anygeometry.__all__ if inspect.isfunction(getattr(anygeometry, name))}
PUBLIC.update({f'editing.{name}': function for name, function in inspect.getmembers(editing, inspect.isfunction)
               if name[0] != '_' and function.__module__ == editing.__name__ and PUBLIC.get(name) is not function})
PUBLIC.update({f'GeometryModel.{name}': function for name, function in inspect.getmembers(GeometryModel, inspect.isfunction)
               if name[0] != '_'})
# These see a model only through an argument with one of these names; the others cannot reach a face.
MODELS = {'model', 'geometry', 'source', 'prepared', 'destination', 'self'}


def names(text, prefix=''):
    return {prefix+name for name in text.split()}


# The face as a record: which edges and vertices it has, its box, its neighbours, its owners, names and history.
TOPOLOGY = names("""
    attachments_for_face attachments_for_member attachments_for_sheet attachments_for_source bounds coedges_using_edge
    conservative_face_bounds control_edges_using_vertex design_snapshot edges_using_vertex entity_bounds_many entity_keys
    entity_ref face_corner_vertices face_uses_using_edge faces_using_edge faces_using_interior_edge group handle id_state
    interior_edges_for_face members_attached_to_face members_attached_to_sheet members_meeting_at_vertex members_using_edge
    nonmanifold_face_uses orphan_control_vertices owner_part radial_face_uses replacement_history replacement_log resolve_handle
    resolve_ref sheets_containing_vertex sheets_using_edge spatial_candidates structural_replacement_history
    supports_topology_face_batch tags_for topological_edges_using_vertex topology_snapshot validate_topology vertex_position
    vertex_role
    """, 'GeometryModel.') | names('query_joint_edge feature_entity_owners to_dict query_approximation_source_binding')
# An edge or a loop alone does not know the face.
EDGES = names("""closest_edge_point edge_length edge_tangent edge_tangent_many evaluate_edge_many oriented_end_tangent
    oriented_end_vertex oriented_start_tangent oriented_start_vertex sample_edge side_length""", 'GeometryModel.') | names(
    'edge_tangent_many evaluate_edge_many')
# Changes after which the check decides on the face, or which do not touch it.
CHANGES = names("""
    add_face_from_loop add_member add_part add_point add_sheet add_solid_box add_to_group begin_replacement_log clone
    extract_model_closure insert_model mark_construction_vertices regenerate_features regenerate_features_detached remove_group
    remove_face remove_entities remove_member remove_sheet reserve_id_state restore_id_state restore_topology reverse_member
    set_document_settings set_face_corners set_face_metadata set_face_parameterization set_face_support_surface set_face_surface
    split_member tag transaction unmark_construction_vertices untag update_face_metadata
    """, 'GeometryModel.') | names("""copy_entities extract_model_closure insert_model reverse_edge transform trim_face
    clone_prepared_geometry""")
OWN_ANSWER = {'GeometryModel.face_contains_uv'}
COORDINATES = names('model_to_world_points world_to_model_points model_to_world_vectors world_to_model_vectors')
ANSWERS = TOPOLOGY | EDGES | CHANGES | OWN_ANSWER | COORDINATES
# A report that says that nothing is decided about the face, and goes on with the others.
UNDECIDED = {
    'strict_audit': lambda answer, face: not (answer.clean or answer.certifiable) and named(answer, face),
    'GeometryModel.strict_audit': lambda answer, face: not (answer.clean or answer.certifiable) and named(answer, face),
    'GeometryModel.audit': lambda answer, face: not (answer.clean or answer.certifiable) and named(answer, face),
    'audit_changed_region': lambda answer, face: not (answer.clean or answer.certifiable),
    'GeometryModel.audit_changed_region': lambda answer, face: not (answer.clean or answer.certifiable),
    'query_intersection': lambda answer, face: (answer.kind is IntersectionKind.UNCLASSIFIED and not answer.components
                                                and UNAVAILABLE in answer.diagnostics[0]),
    'clip_line_to_face': lambda answer, face: answer.kind is IntersectionKind.UNSUPPORTED and not answer.components,
    'query_trim_domain_relation': lambda answer, face: answer.relation.name == 'UNRESOLVED' and answer.boundary.name == 'UNKNOWN',
    'plan_independent_components': lambda answer, face: not answer.components and [
        handle.id for refusal in answer.refusals for handle in refusal.entities] == [face],
    'query_trimmed_surface_charts_by_face': lambda answer, face: [
        (item.face.id, item.charts is None and UNAVAILABLE in str(item.error)) for item in answer.results] == [
            (face, True), (face+1, False)],
    'closest_point_normals': lambda answer, face: not answer[1].any(),
    'has_current_intersection_preparation': lambda answer, face: answer is False,
    'query_prepared_partition_disjoint_interiors': lambda answer, face: answer is False,
    'query_same_support_material_disjoint_interiors': lambda answer, face: answer is False,
    'source_tensor_chart': lambda answer, face: answer is None,
    'query_translational_profile_interfaces': lambda answer, face: answer is None,
}
# Refused with the words of main: for every NURBS face, or because the curve would have to be proved in its new place.
MAINS_REFUSAL = names("""
    circular_pattern copy_rotated copy_translated linear_pattern mirror_entities move_entities pattern_entities
    rectangular_pattern rotate_entities translate_entities""") | names("""
    declare_prepared_sheet find_coplanar_overlaps fragment_coplanar_overlaps intersect_faces plan_coplanar_fragmentation
    plan_plane_split query_cylinder_atlas query_cylinder_patch query_prepared_authored_boundary_correspondence
    query_prepared_authored_constraint_scope query_prepared_authored_face_definition query_prepared_edge_subcurve_preimages
    query_prepared_face_preimages query_prepared_member_sheet_joint_component query_prepared_member_sheet_joint_network
    query_prepared_mixed_sheet_joint_network query_prepared_model_scope query_prepared_native_arc_parameter_maps
    query_prepared_native_material_reference_scope
    query_prepared_planar_member_sheet_network query_prepared_sheet_joint_component query_prepared_vertex_preimages
    reverse_face split_face_at strip_face
    """) | names('extrude face_side_lengths move_point remove_edge remove_vertex revolve', 'GeometryModel.')
# They need a plan or a result that only a function above, or a test below, could have made for the face.
NEEDS_A_RESULT = names("""
    apply_coplanar_fragmentation apply_imprint apply_intersections apply_plane_split chart_definition_fingerprint
    evaluate_cylinder_occurrences evaluate_cylinder_patch_occurrences evaluate_material_surface_region
    evaluate_prepared_authored_face evaluate_trimmed_surface_chart query_prepared_authored_boundary_stations
    query_prepared_authored_curve_stations query_prepared_authored_internal_stations query_prepared_authored_material_stations
    query_prepared_material_source_transfer query_prepared_native_arc_station_incidence query_prepared_source_station_transport
    set_prepared_face_corners share_intersection_steps
    """) | {name for name in PUBLIC if name.startswith('validate_') and name not in ('validate_sketch_cut', 'validate_panel_geometry')}
BELOW = names('survey_intersections plan_intersections plan_imprint write_geometry materialize_sketch_on_plane')
# They make something new from other arguments, or concern a kind of entity that is not a face or its edge.
OTHERS = names("""
    add_arc add_attachment add_change_hook add_curve add_face add_faces add_interior_edge add_junction add_line add_lines add_members
    add_plate add_points add_polyline add_solid_prism add_spline arc_frame construction_owner ensure_attachment ensure_junction
    loft order_loop record_replacement record_replacements_atomic regenerate_solid_prism remove_attachment remove_change_hook
    remove_interior_edge remove_junction remove_part resolve_structural_key restore_design set_solid_face_group
    solid_region_snapshot validate_solid_region_snapshot""", 'GeometryModel.') | names("""
    capture_reference_link capture_sketch_reference reference_source_signature resolve_reference_source surviving_reference_links
    """)
SKIPPED = NEEDS_A_RESULT | BELOW | OTHERS


def reaches_a_model(function):
    return bool(MODELS & set(inspect.signature(function).parameters))


CALLED = sorted(name for name, function in PUBLIC.items() if reaches_a_model(function) and name not in SKIPPED)


def named(report, face):
    return ('face', face) in {(entity.kind, entity.id) for issue in report.issues for entity in issue.entities}


def call(name, model, values):
    given, keywords = [], {}
    for parameter in inspect.signature(PUBLIC[name]).parameters.values():
        if parameter.name == 'self':
            given.append(model)
        elif parameter.default is parameter.empty and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL):
            keywords[parameter.name] = values[parameter.name]
    if name == 'GeometryModel.face_contains_uv':
        keywords['uv'] = (.5, .1)
    if name in ('query_same_support_material_disjoint_interiors', 'query_prepared_partition_disjoint_interiors'):
        keywords.update(first_face=values['first'], second_face=values['second'])
    if name in ('GeometryModel.remove_face', 'GeometryModel.remove_entities'):
        assert values['face'] not in {use.face_id for use in model.face_uses.values()}
    return PUBLIC[name](*given, **keywords)


def test_the_tables_name_existing_functions_once():
    tables = [TOPOLOGY, EDGES, CHANGES, OWN_ANSWER, COORDINATES, set(UNDECIDED), MAINS_REFUSAL, NEEDS_A_RESULT, BELOW, OTHERS]
    assert not set().union(*tables)-set(PUBLIC)
    assert sum(map(len, tables)) == len(set().union(*tables))
    assert len(CALLED) > 150


@pytest.mark.parametrize('name', CALLED)
def test_every_public_function_refuses_the_face_or_is_known_to_read_it(cases, name):
    twin, case = cases
    model, values = case.arguments()
    if name in ANSWERS:
        call(name, model, values)
        assert model.validate_topology() == ()
    elif name in UNDECIDED:
        assert UNDECIDED[name](call(name, model, values), case.face)
    elif name in MAINS_REFUSAL:
        with pytest.raises((GeometryError, ValueError)) as refusal:
            call(name, model, values)
        assert not isinstance(refusal.value, CurveTrimmedFaceUnavailable) and str(refusal.value)
    else:
        with pytest.raises(CurveTrimmedFaceUnavailable, match=UNAVAILABLE):
            call(name, model, values)


REFUSES = sorted(set(CALLED)-ANSWERS-set(UNDECIDED)-MAINS_REFUSAL)
# The twin has no answer either, because nothing inverts a NURBS sheet or because the call has no real definition or loop.
NOT_FOR_THE_TWIN = names("""closest_point fragment_face project project_to_face_many punch_hole split_face split_face_between
    apply_sketch_cut materialize_sketch validate_sketch_cut""") | names("""closest_face face_local_uv face_local_uv_many
    face_support_local_uv project_to_face project_to_face_many""", 'GeometryModel.')


@pytest.mark.parametrize('name', sorted(set(REFUSES)-NOT_FOR_THE_TWIN))
def test_the_same_call_is_answered_for_the_twin(cases, name):
    call(name, *cases[0].arguments())


# ------------------------------------------------------------------ the variants that change the way through a function


def refuses(ask):
    with pytest.raises(CurveTrimmedFaceUnavailable, match=UNAVAILABLE):
        ask()


@pytest.mark.parametrize('quantity', ['auto', 'area', 'perimeter', 'centroid', 'normal', 'distance', 'angle', 'radius', 'length'])
def test_measure_refuses_every_quantity_with_every_other_entity(cases, quantity):
    model, values = cases[1].arguments()
    face = values['reference']
    refuses(lambda: measure(model, face, quantity=quantity))
    for other in (model.entity_ref('face', cases[1].plate), model.entity_ref('vertex', 1), model.entity_ref('edge', cases[1].line)):
        refuses(lambda: measure(model, (face, other), quantity=quantity))        # noqa: B023
        refuses(lambda: measure(model, (other, face), quantity=quantity))        # noqa: B023


def test_the_edges_of_the_face_are_not_split(cases):
    model, _values = cases[1].arguments()
    for use in model.faces[cases[1].face].loop:
        refuses(lambda: model.split_edge(use.edge, .5))                          # noqa: B023
        refuses(lambda: model.split_edge(use.edge, .5, remap_attachments=True))  # noqa: B023
    model.split_edge(cases[1].line, .5)


def test_material_moments_shells_and_display(cases):
    model, _values = cases[1].arguments()
    face, plate = cases[1].face, cases[1].plate
    refuses(lambda: MaterialDomain.from_model(model, face))
    refuses(lambda: model._material_domain(face))
    refuses(lambda: _boundary_proof(model, model.faces[face], model.faces[face].surface))
    refuses(lambda: face_moments(model, face, Frame((0, 0, 0), (1, 0, 0), (0, 1, 0))))
    refuses(lambda: closed_shell(model, [plate, face]))
    refuses(lambda: enclosed_volume(model, [plate, face]))
    refuses(lambda: hydrostatics(model, [plate, face], (0, 0, 0)))
    with pytest.raises(GeometryError, match='support is not a plane'):
        face_display_mesh(model, face, DisplayTolerance(.1))
    with pytest.raises(GeometryError, match='VOLUME_SURFACE_UNSUPPORTED: face 1 near the box'):
        plan_volume_cut(model, BoxVolume((.2, -1, -2), (.6, 2, 2)))


def test_a_separate_parameterization_is_refused(cases):
    model, _values = cases[1].arguments()
    with pytest.raises(GeometryError, match='takes no separate parameterization'):
        model.set_face_parameterization(cases[1].face, Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))


def test_changes_end_in_a_checked_face(cases):
    model, _values = cases[1].arguments()
    face = cases[1].face
    before = model.face_contains_uv(face, (.5, .1)), model.face_contains_uv(face, (.5, .9))
    reverse_edge(model, model.faces[face].loop[0].edge)
    assert (model.face_contains_uv(face, (.5, .1)), model.face_contains_uv(face, (.5, .9))) == before == (True, False)
    made = Builder(SHEET, model)

    def hole(*corners):
        return tuple(OrientedEdge(edge, forward) for edge, forward in made.loop(*corners))
    with pytest.raises(GeometryError, match='turns the same way|is not inside|cross'):
        trim_face(model, face, [hole((.4, .05), (.4, .4), (.6, .4), (.6, .05))])
    trim_face(model, face, [hole((.4, .05), (.4, .15), (.6, .15), (.6, .05))])
    assert not model.face_contains_uv(face, (.5, .1)) and model.face_contains_uv(face, (.5, .2))
    model.remove_face(face)
    assert face not in model.faces and model.validate_topology() == ()


# ------------------------------------------------------------------ containment and bounds through the model


def bent(u, v):
    """SHEET with a crease along u = 1/2."""
    return u, v, abs(u-.5)


def creased():
    return NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.), tuple((bent(u, 0.), bent(u, 1.)) for u in (0., .5, 1.)))


def flat_wall():
    """z = 2v - 1/2 over the creased sheet: v = 1/4 + |u - 1/2|/2 on it, with a corner on the crease."""
    from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
    from test_nurbs_pair_publication import owner
    other = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((-1., -.25, -1.), (2., -.25, -1.)), ((-1., 1.25, 2.), (2., 1.25, 2.))))
    return NurbsSurfaceIntersectionCurve(owner(creased(), other))


def test_containment_on_the_flat_face(cases):
    model, _values = cases[1].arguments()
    face = cases[1].face
    for i in range(1, 16):
        for j in range(1, 16):
            u, v = Q(i, 16), Q(j, 16)
            if v != height(u):
                assert model.face_contains_uv(face, (float(u), float(v))) is (v < height(u))
    # a pair of exact numbers is not rounded on the way: both round to a point on the edge v = 0
    assert model.face_contains_uv(face, (Q(1, 2), Q(1, 10**8))) and not model.face_contains_uv(face, (Q(1, 2), -Q(1, 10**8)))
    near = height(Q(1, 3))
    for shift, answer in ((-Q(1, 10**8), True), (Q(1, 10**8), False)):
        assert model.face_contains_uv(face, (Q(1, 3), near+shift)) is answer is curve_trimmed_face_contains(
            model, face, (Q(1, 3), near+shift))
    with pytest.raises(GeometryError, match='too close|within the chart tolerance|not certified'):
        model.face_contains_uv(face, (Q(1, 3), near))
    for wrong in ((.5,), (.5, .1, 0.), 'ab', None, (.5, 'a')):
        with pytest.raises(GeometryError):
            model.face_contains_uv(face, wrong)


def test_containment_with_a_closed_hole_in_a_smaller_square():
    made = Builder(SHEET2)
    circle = scalar_circle()
    start = tuple(map(float, circle.for_support(SHEET2).chart([0.])[0]))
    middle = tuple(map(float, circle.for_support(SHEET2).chart([.5])[0]))
    model = made.model
    from test_nurbs_curve_faces import circle_loop
    shapes = [(shape, tuple(map(float, p)), tuple(map(float, q))) for shape, p, q, _forward in circle_loop()]
    loop = [made.curve(shape, p, q) for shape, p, q in shapes]
    square = made.loop((.125, .125), (.875, .125), (.875, .875), (.125, .875))
    try:
        face = made.face(square, loop)
    except GeometryError as refusal:
        assert 'turns the same way' in str(refusal)
        face = made.face(square, [(edge, not forward) for edge, forward in loop[::-1]])
    assert start != middle and is_curve_trimmed_face(model, model.faces[face])
    for i in range(1, 20):
        for j in range(1, 20):
            u, v = Q(i, 20), Q(j, 20)
            distance = (u-Q(1, 2))**2+(v-Q(1, 2))**2
            if distance != Q(1, 16):
                inside = Q(1, 8) < u < Q(7, 8) and Q(1, 8) < v < Q(7, 8) and distance > Q(1, 16)
                assert model.face_contains_uv(face, (u, v)) is inside


def test_bounds_and_containment_across_a_crease():
    surface = creased()
    made = Builder(surface)
    shape = flat_wall()
    ends = [tuple(point) for point in shape.for_support(surface).chart([0., 1.])]
    left, right = sorted(ends)
    assert np.allclose((left, right), ((0., .5), (1., .5)))
    face = made.face([made.curve(shape, right, left), *made.chain(left, (0., 0.), (1., 0.), right)])
    low, high = np.split(np.asarray(made.model.conservative_face_bounds(face)), 2)
    for i in range(33):
        for j in range(17):
            u = i/32
            v = j/16*(.25+abs(u-.5)/2)
            assert np.all(low <= bent(u, v)) and np.all(high >= bent(u, v))
    for u in (.25, .5-1e-6, .5, .5+1e-6, .75):
        edge = .25+abs(u-.5)/2
        assert made.model.face_contains_uv(face, (u, edge-1e-6)) and not made.model.face_contains_uv(face, (u, edge+1e-6))
    again = from_dict(to_dict(made.model))
    assert to_dict(again) == to_dict(made.model)


# ------------------------------------------------------------------ whole models


def beside(kind):
    """A model with the new face and something that crosses it at (.5, .1, 0) or (.3, .1, 0), or touches it there."""
    model = GeometryModel()
    face = add_face(model, True)
    if kind == 'plate':
        return model, face, model.handle('face', crossing_plate(model))
    if kind == 'cylinder':
        arc = model.add_arc(*points(model, (.4, .1, -1), (.5, .2, -1), (.6, .1, -1)))
        return model, face, model.handle('face', model.extrude([arc], (0, 0, 2.))[0])
    if kind == 'nurbs':
        wall = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                            (((.5, -.5, -.5), (.5, -.5, .5)), ((.5, .5, -.4), (.5, .5, .6))))
        made = Builder(wall, model)
        return model, face, model.handle('face', made.face(made.loop((0., 0.), (1., 0.), (1., 1.), (0., 1.))))
    if kind == 'curved member':
        edge = model.add_arc(*points(model, (.3, .1, -1), (.4, .1, 0), (.3, .1, 1)))
    else:
        edge = model.add_line(*points(model, (.3, .1, -1), (.3, .1, 1)))
    return model, face, model.handle('member', model.add_member([edge]))


@pytest.mark.parametrize('kind', ['plate', 'cylinder', 'nurbs', 'curved member', 'member'])
def test_whole_model_questions_name_the_face_and_go_on(kind):
    model, face, other = beside(kind)
    handle = model.handle('face', face)
    for report in (strict_audit(model), model.audit(), model.audit_changed_region(model.last_change_set)):
        assert not report.clean and not report.certifiable
    assert named(strict_audit(model), face)
    for pair in ((handle, other), (other, handle)):
        result = query_intersection(model, *pair)
        assert result.kind is IntersectionKind.UNCLASSIFIED and not result.components and UNAVAILABLE in result.diagnostics[0]
    far = [model.handle('face', model.add_plate(points(model, *((x, y, z) for y, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))))))
           for x in (5,)]
    far.append(model.handle('face', model.add_plate(points(model, (4, .2, -1), (6, .2, -1), (6, .2, 1), (4, .2, 1)))))
    survey = survey_intersections(model, [handle, other, *far], policy=IntersectionBatchPolicy())
    assert [('face', face)] == [operand for item in survey.refused for operand in item.operands if operand == ('face', face)]
    assert survey.arrangements                                                    # the two far plates
    refuses(lambda: plan_intersections(model, [handle, other], policy=IntersectionBatchPolicy()))
    refuses(lambda: plan_intersections(model, [model.handle('sheet', model.add_sheet([face])), *far], policy=IntersectionBatchPolicy()))
    review = review_geometry(model)
    assert not review.complete and any(('face', face) in {(ref.kind, ref.id) for ref in item.refs} for item in review.findings)
    assert any(('face', face) in {(ref.kind, ref.id) for ref in item.refs} for item in diagnose_geometry(model).findings)
    assert describe_model(model)['entity_counts']['face'] == len(model.faces)
    assert 'area' not in summarize_entity(model, handle, detail=True).measurements
    assert len(describe_entities(model, [handle, other]).entities) == 2


def test_a_sheet_with_the_face_is_undecided_as_a_whole():
    """What is found on the other faces of the sheet must not stand as the whole answer."""
    model, face, other = beside('curved member')
    plate = model.add_plate(points(model, (0, 0, .5), (1, 0, .5), (1, 1, .5), (0, 1, .5)))
    assert query_intersection(model, other, model.handle('sheet', model.add_sheet([plate]))).components
    model.remove_sheet(1)
    sheet = model.handle('sheet', model.add_sheet([plate, face], policy=SheetTopologyPolicy(
        connectivity=ConnectivityPolicy.ALLOW_DISCONNECTED)))
    for pair in ((other, sheet), (sheet, other)):
        result = query_intersection(model, *pair)
        assert result.kind is IntersectionKind.UNCLASSIFIED and not result.components


def test_the_pair_tests_of_the_audit_do_not_decide(cases):
    twin, case = cases
    for subject, answers in ((twin, {True, None}), (case, {None})):
        model, _values = subject.arguments()
        far = model.add_line(*points(model, (.3, .1, 3), (.3, .1, 4)))
        corner = model.edges[far].start
        plate = model.add_plate(points(model, (0, 0, 5), (1, 0, 5), (1, 1, 5)))
        found = [edge_face(model, far, subject.face, 1e-9), vertex_face(model, corner, subject.face, 1e-9),
                 face_face(model, subject.face, plate, 1e-9), face_face(model, plate, subject.face, 1e-9)]
        assert set(found) <= answers and (True in found) is (subject is twin)


def test_two_faces_of_one_sheet_on_both_sides_of_the_curve():
    model = GeometryModel()
    below = add_face(model, True)
    made = Builder(SHEET, model)
    curve = model.faces[below].loop[0]
    ends = model.oriented_end_vertex(curve), model.oriented_start_vertex(curve)
    made.vertices.update({tuple(map(float, LEFT)): ends[0], tuple(map(float, RIGHT)): ends[1]})
    above = made.face([(curve.edge, not curve.forward), *made.chain(tuple(map(float, RIGHT)), (1., 1.), (0., 1.),
                                                                   tuple(map(float, LEFT)))])
    assert model.validate_topology() == ()
    first, second = model.handle('face', below), model.handle('face', above)
    refuses(lambda: query_material_surface_regions(model, [first, second]))
    refuses(lambda: query_trimmed_surface_charts(model, [first, second]))
    try:
        answer = query_same_support_material_disjoint_interiors(model, first, second)
    except GeometryError:
        answer = False
    assert answer is False                                                        # overlap, unsupported or unknown
    refuses(lambda: closed_shell(model, [below, above]))
    refuses(lambda: model.split_edge(curve.edge, .5))


def test_no_preparation_is_current_beside_the_face(cases):
    """The prepared questions need one, so they have no answer about the face."""
    model, _values = cases[1].arguments()
    prepared = clone_prepared_geometry(model)
    far = [prepared.add_plate(points(prepared, (5, -1, -1), (5, 1, -1), (5, 1, 1), (5, -1, 1))),
           prepared.add_plate(points(prepared, (4, .2, -1), (6, .2, -1), (6, .2, 1), (4, .2, 1)))]
    plan = plan_intersections(prepared, [prepared.handle('face', face) for face in far], policy=IntersectionBatchPolicy())
    apply_intersections(prepared, plan, policy='connect')
    assert len(prepared.faces) > len(model.faces)+2 and not has_current_intersection_preparation(prepared)
    assert prepared.validate_topology() == ()


# ------------------------------------------------------------------ faces that exist only inside a transaction


def test_a_temporary_face_follows_the_same_rules(cases):
    model, _values = cases[1].arguments()
    faces = len(model.faces)
    with model.transaction():
        face = add_face(model, True, SHEET2, scalar_parabola)
        assert model.face_contains_uv(face, (.5, .1)) and not model.face_contains_uv(face, (.5, .9))
        refuses(lambda: model.face_trim_loops_uv(face))
        refuses(lambda: model.face_point(face, .5, .1))
        refuses(lambda: MaterialDomain.from_model(model, face))
        model.remove_face(face)
    assert len(model.faces) == faces
    with pytest.raises(GeometryError):                   # a refused edit makes the whole transaction fail, also when it is caught
        with model.transaction():
            face = add_face(model, True, SHEET2, scalar_parabola)
            refuses(lambda: model.split_edge(model.faces[face].loop[0].edge, .5))
            model.remove_face(face)
    assert len(model.faces) == faces and model.validate_topology() == ()


# ------------------------------------------------------------------ every reader of loops in the sources

SOURCE = Path(anygeometry.__file__).parent


def readers():
    """(module, function) of all functions that take a model and a face, need nothing else, and read ``loop`` or ``holes``."""
    for path in sorted(SOURCE.rglob('*.py')):
        for function in ast.parse(path.read_text(encoding='utf-8')).body:
            if not isinstance(function, ast.FunctionDef) or not any(
                    isinstance(node, ast.Attribute) and node.attr in ('loop', 'holes') for node in ast.walk(function)):
                continue
            arguments = function.args
            given = [item.arg for item in arguments.args]
            needed = given[:len(given)-len(arguments.defaults)]
            if (len(needed) == 2 and needed[0] in ('model', 'geometry') and needed[1] in ('face', 'face_id', 'faces', 'face_ids')
                    and None not in arguments.kw_defaults):
                yield '.'.join(path.relative_to(SOURCE).with_suffix('').parts), function.name, needed[1]


READERS = list(readers())
# What these say about the face is true or nothing: a list of its edges, a digest, or "not mine".
HARMLESS = names("""
    _straight_face_contacts._patch_corners _translational_pairs._sweep batch_intersections._authored_rectangles
    bounded_cut_cells._boundary_edges cleaner._polygon_data curves.has_certified_boundary curves.has_in_plane_curves
    extruded_supports.extruded_support face_measures._loops face_moments._chart_box face_moments.has_hole_directions
    face_moments.winding_with_outer hydrostatics._hull_points interior_edges._coalesced_trim
    interior_edges._face_boundary_checksum intersections._face_length_scale intersections._face_plane
    model._material_domain_inputs native_support_snapshots._translation_snapshot nurbs_curve_faces._require_valid nurbs_curve_faces.is_curve_trimmed_face
    nurbs_intersection_faces.has_intersection_edges nurbs_intersection_faces.validate_intersection_face
    nurbs_section_faces.has_section_edges nurbs_section_faces.validate_nurbs_section_face
    nurbs_sweep_chart.source_sweep_chart_model plane_section_plate.validate_complete_path_face
    r4_cone_interior.replay_cone_graph_child r4_cylinder_tangent_point._plate_region r4_loop_cover.face_content
    r4_orthogonal_trim.certificate_for_loops r4_periodic_chart.validate_authored_angular_face
    r4_periodic_chart.validate_periodic_face r4_rational_child.certificate_if_applicable r4_skew_incidence._boundary_vertices
    r4_trim_membership.certificate_for section_faces.has_section_edges section_faces.validate_plane_section_face
    shell_volume._holes_with_outer shell_detail._boundary_polylines
    source_tensor_chart._require_tensor_runtime source_tensor_chart.source_tensor_chart volume_cut._face_edges
    """)


@pytest.mark.parametrize(('module', 'name', 'kind'), READERS, ids=lambda value: value)
def test_every_reader_of_loops_refuses_or_is_known(cases, module, name, kind):
    model, values = cases[1].arguments()
    argument = {'face': model.faces[cases[1].face], 'face_id': cases[1].face}.get(kind, [cases[1].face])
    function = getattr(importlib.import_module(f'anygeometry.{module}'), name)
    if f'{module}.{name}' in HARMLESS:
        function(model, argument)
        return
    with pytest.raises((GeometryError, AttributeError)):
        function(model, argument)


def test_an_old_form_keeps_its_rules_when_a_side_is_split():
    """The full square with one closed curve as its hole is not gated, also not while a split side makes it invalid."""
    from test_nurbs_curve_faces import circle_loop
    made = Builder(SHEET2)
    model = made.model
    loop = [made.curve(shape, p, q) for shape, p, q, _forward in circle_loop()]
    square = made.loop((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    face = made.face(square, loop)
    side = model.faces[face].loop[0].edge
    assert not is_curve_trimmed_face(model, model.faces[face]) and model.face_contains_uv(face, (.1, .1))
    before = to_dict(model)
    with pytest.raises(GeometryError, match='NURBS pair imprint requires an authored complete chart rectangle'):
        model.split_edge(side, .5)
    assert to_dict(model)['faces'] == before['faces'] and to_dict(model)['edges'] == before['edges']
    with model.transaction():
        _vertex, halves = model.split_edge(side, .5)
        assert not is_curve_trimmed_face(model, model.faces[face]) and len(model.faces[face].loop) == 5
        assert np.allclose(model.face_point(face, .1, .1), (.1, .1, 0.)) and len(model.face_trim_loops_uv(face)) == 2
        model.remove_face(face)
    assert not model.faces and set(halves) <= set(model.edges)
