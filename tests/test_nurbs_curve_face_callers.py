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
import pkgutil
import re

import numpy as np
import pytest

import anygeometry
from _curve_face_cases import LEFT, RIGHT, SHEET, SHEET2, Builder, height, parabola, scalar_circle, scalar_parabola
from anygeometry import (ConnectivityPolicy, GeometryError, GeometryModel, IntersectionBatchPolicy, IntersectionKind,
                         IntersectionResult, Plane,
                         SheetTopologyPolicy, apply_intersections, bounded_nurbs, clone_prepared_geometry,
                         curved_intersections, editing, find_coplanar_overlaps, from_dict,
                         has_current_intersection_preparation, measure, nurbs_pair_imprint, plan_plane_split,
                         split_face_at, strip_face, plan_intersections, query_intersection, query_material_surface_regions,
                         query_same_support_material_disjoint_interiors, query_trimmed_surface_charts, reverse_edge, strict_audit,
                         survey_intersections, to_dict, trim_face)
from anygeometry.automation import AutomationError
from anygeometry.automation.planning import _selector
from anygeometry.automation.selection import describe_entities, describe_model, select_entities, summarize_entity
from anygeometry.boundary_contacts import plane_boundary_contacts
from anygeometry.bounded_cut_graph import stage_bounded
from anygeometry.cleaner import review_geometry
from anygeometry.cleaner_diagnostics import diagnose_geometry
from anygeometry.display_tessellation import DisplayTolerance, face_display_mesh
from anygeometry.entities import OrientedEdge
from anygeometry.face_moments import Frame, face_moments
from anygeometry.hydrostatics import hydrostatics
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.nurbs import NurbsSurface
from anygeometry.nurbs_curve_faces import curve_trimmed_face_contains
from anygeometry.nurbs_intersection_faces import CurveTrimmedFaceUnavailable, is_curve_trimmed_face
from anygeometry.section_audit import edge_face, face_face, vertex_face
from anygeometry.shell_volume import closed_shell, enclosed_volume
from anygeometry.source_cell_complex import _boundary_proof
from anygeometry.tensor_interfaces import disjoint_plane_nurbs_faces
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
SOURCE = Path(anygeometry.__file__).parent


def carried(value):
    """The names a value may be, without a copy: ``a``, ``a or b``, ``a if c else b``, ``(b := a)``."""
    if isinstance(value, ast.Name):
        return {value.id}
    parts = {ast.BoolOp: lambda: value.values, ast.IfExp: lambda: (value.body, value.orelse), ast.NamedExpr: lambda: (value.value,)}
    return {name for part in parts.get(type(value), tuple)() for name in carried(part)}


def readers_of_a_model(sources):
    """(module, function, parameter) for each parameter whose faces or edges are read, also by what it is passed on to.

    ``sources`` gives the text of each module. The list does not depend on how a model is called: a parameter is followed
    through other names and through calls by name or as ``module.function``, however the module was imported. A function that
    only calls methods of a model is not in it: they refuse by themselves (``PUBLIC``).
    """
    given, passed, found = {}, {}, set()
    for module, text in sources.items():
        tree, home, parts = ast.parse(text), {}, module.split('.')
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                origin = '.'.join((*(parts[:-node.level] if node.level else ()), *filter(None, [node.module])))
                home.update({item.asname or item.name: (origin, item.name) for item in node.names})
            elif isinstance(node, ast.Import):                       # ``import a.b`` gives the name ``a``
                for item in node.names:
                    top = item.name if item.asname else item.name.partition('.')[0]
                    home[item.asname or top] = (top,)
        for function in tree.body:
            if not isinstance(function, ast.FunctionDef):
                continue
            places = [item.arg for item in (*function.args.posonlyargs, *function.args.args)]
            means = {name: {name} for name in (*places, *(item.arg for item in function.args.kwonlyargs))}
            given[module, function.name] = places
            nodes, size = list(ast.walk(function)), -1
            while size != sum(map(len, means.values())):
                size = sum(map(len, means.values()))
                for node in nodes:
                    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                        behind = set().union(*(means.get(name, ()) for name in carried(node.value)))
                        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                            if behind and isinstance(target, ast.Name):
                                means.setdefault(target.id, set()).update(behind)

            def behind(value):
                return set().union(*(means.get(name, ()) for name in carried(value)))        # noqa: B023
            for node in nodes:
                if isinstance(node, ast.Attribute) and node.attr in FACE_RECORDS:
                    found.update((module, function.name, name) for name in behind(node.value))
                elif isinstance(node, ast.Call):
                    called = None
                    if isinstance(node.func, ast.Name):
                        called = home.get(node.func.id, (module, node.func.id))
                        if node.func.id == 'getattr' and getattr(node.args[1], 'value', None) in FACE_RECORDS:
                            found.update((module, function.name, name) for name in behind(node.args[0]))
                    elif isinstance(node.func, ast.Attribute):
                        first, _dot, rest = ast.unparse(node.func.value).partition('.')
                        if first in home:
                            called = '.'.join((*home[first], *filter(None, [rest]))), node.func.attr
                    for place, value in (*enumerate(node.args), *((item.arg, item.value) for item in node.keywords)):
                        if called:
                            passed.setdefault((called, place), set()).update(
                                (module, function.name, name) for name in behind(value))
    todo = list(found)
    while todo:
        module, name, parameter = todo.pop()
        places = given[module, name]
        for place in (parameter, *([places.index(parameter)] if parameter in places else [])):
            for caller in passed.get(((module, name), place), set())-found:
                found.add(caller)
                todo.append(caller)
    return found


FACE_RECORDS = ('faces', 'edges', 'face_uses', '_require_face')
SOURCES = {'.'.join(('anygeometry', *path.relative_to(SOURCE).with_suffix('').parts)): path.read_text(encoding='utf-8')
           for path in sorted(SOURCE.rglob('*.py'))}
READS = readers_of_a_model(SOURCES)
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
# Refused with the words of main, because the curve would have to be proved in its new place.
MOVES = names("""
    circular_pattern copy_rotated copy_translated linear_pattern mirror_entities move_entities pattern_entities
    rectangular_pattern rotate_entities translate_entities""")
# Refused for the twin as well: no NURBS face, no face without four corners, not without a current preparation. Nothing is
# learnt here about the new face; those that go further with other arguments are called below.
REFUSED_FOR_BOTH = names("""
    declare_prepared_sheet find_coplanar_overlaps fragment_coplanar_overlaps intersect_faces plan_coplanar_fragmentation
    query_cylinder_atlas query_cylinder_patch query_prepared_authored_boundary_correspondence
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
    """) | {name for name in PUBLIC if name.startswith('validate_')
             and name not in ('validate_sketch_cut', 'validate_panel_geometry')}
BELOW = names('survey_intersections plan_intersections plan_imprint write_geometry materialize_sketch_on_plane')
# They make something new from other arguments, or concern a kind of entity that is not a face or its edge.
OTHERS = names("""
    add_arc add_attachment add_change_hook add_curve add_face add_faces add_interior_edge add_junction add_line add_lines
    add_members add_plate add_points add_polyline add_solid_prism add_spline arc_frame construction_owner
    ensure_attachment ensure_junction
    loft order_loop record_replacement record_replacements_atomic regenerate_solid_prism remove_attachment remove_change_hook
    remove_interior_edge remove_junction remove_part resolve_structural_key restore_design set_solid_face_group
    solid_region_snapshot validate_solid_region_snapshot""", 'GeometryModel.') | names("""
    capture_reference_link capture_sketch_reference reference_source_signature resolve_reference_source surviving_reference_links
    """)
SKIPPED = NEEDS_A_RESULT | BELOW | OTHERS


def reaches_a_model(function):
    parameters = inspect.signature(function).parameters
    return bool(MODELS & set(parameters)) or any(
        (function.__module__, function.__name__, name) in READS for name in parameters)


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
    tables = [TOPOLOGY, EDGES, CHANGES, OWN_ANSWER, COORDINATES, set(UNDECIDED), MOVES, REFUSED_FOR_BOTH,
              NEEDS_A_RESULT, BELOW, OTHERS]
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
    elif name in MOVES | REFUSED_FOR_BOTH:
        with pytest.raises((GeometryError, ValueError)) as refusal:
            call(name, model, values)
        assert not isinstance(refusal.value, CurveTrimmedFaceUnavailable) and str(refusal.value)
        if name in REFUSED_FOR_BOTH:
            with pytest.raises((GeometryError, ValueError)):
                call(name, *twin.arguments())
        else:
            call(name, *twin.arguments())
    else:
        with pytest.raises(CurveTrimmedFaceUnavailable, match=UNAVAILABLE):
            call(name, model, values)


REFUSES = sorted(set(CALLED)-ANSWERS-set(UNDECIDED)-MOVES-REFUSED_FOR_BOTH)
# The twin has no answer either, because nothing inverts a NURBS sheet or because the call has no real definition or loop;
# plan_plane_split takes no model with a member.
NOT_FOR_THE_TWIN = names("""
    closest_point fragment_face plan_plane_split project project_to_face_many punch_hole split_face split_face_between
    apply_sketch_cut materialize_sketch validate_sketch_cut""") | names("""closest_face face_local_uv face_local_uv_many
    face_support_local_uv project_to_face project_to_face_many""", 'GeometryModel.')


@pytest.mark.parametrize('name', sorted(set(REFUSES)-NOT_FOR_THE_TWIN))
def test_the_same_call_is_answered_for_the_twin(cases, name):
    call(name, *cases[0].arguments())


WORDS = {'a sampled trim': 'face_trim_loops_uv', 'a trim polyline': 'trim_loops_uv_certified', 'a normal': 'face_normal',
         'an edge in local coordinates': 'face_boundary_uv', 'a nearest point': 'project_to_face project_to_face_many closest_face',
         'a point of the face': 'face_point face_support_point evaluate_face_many',
         'a derivative': 'face_derivatives_many face_normal_many',
         'a local coordinate': 'face_local_uv face_local_uv_many face_support_local_uv', 'splitting an edge': 'split_edge'}


@pytest.mark.parametrize(('what', 'name'), [
    *((what, f'GeometryModel.{name}') for what, group in WORDS.items() for name in group.split()),
    ('a sketch plane', 'face_sketch_plane'), ('a measurement', 'measure'), ('a plane split', 'plan_plane_split'),
    ('a material region', 'query_material_surface_regions')])
def test_each_function_refuses_by_itself(cases, what, name):
    """Not only because something that it calls refuses: then an early answer, as for no points at all, would pass."""
    model, values = cases[1].arguments()
    with pytest.raises(CurveTrimmedFaceUnavailable, match=f'face {cases[1].face}: {what} {UNAVAILABLE}'):
        call(name, model, values)
    none = {key: np.empty((0, size)) for key, size in (('uv', 2), ('points', 3), ('xyz', 3))}
    if set(none) & set(inspect.signature(PUBLIC[name]).parameters):
        with pytest.raises(CurveTrimmedFaceUnavailable, match=what):
            call(name, model, {**values, **none})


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
    with pytest.raises(GeometryError, match='VOLUME_SURFACE_UNSUPPORTED: face 1: a volume cut'):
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


def bulging():
    """z = 8 u(1-u) v(3/8-v), cut at v = 3/8: all edges of the face lie in z = 0, and its middle reaches z = 9/128."""
    from anygeometry.nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
    from test_nurbs_pair_publication import owner
    along, across = (0., .5, 0.), (0., .1875, -.625)                    # Bezier values of u(1-u) and of v(3/8-v)
    ends = (0.,)*3+(1.,)*3
    surface = NurbsSurface(2, 2, ends, ends, tuple(tuple((i/2, j/2, 8*along[i]*across[j]) for j in range(3)) for i in range(3)))
    wall = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                        (((-1., .375, -1.), (-1., .375, 2.)), ((2., .375, -1.), (2., .375, 2.))))
    shape = NurbsSurfaceIntersectionCurve(owner(surface, wall))
    left, right = sorted(tuple(point) for point in shape.for_support(surface).chart([0., 1.]))
    made = Builder(surface)
    return made.model, made.face([made.curve(shape, right, left), *made.chain(left, (0., 0.), (1., 0.), right)])


INSIDE = (.45, .15, .05), (.55, .2, .08)


def test_what_bulges_between_the_edges_is_not_left_out():
    model, face = bulging()
    assert np.allclose(model.faces[face].surface.evaluate(.5, .1875), (.5, .1875, 9/128))
    assert model.face_contains_uv(face, (.5, .1875))
    assert max(model.entity_bounds_many([('edge', use.edge)])[0][5] for use in model.faces[face].loop) < 1e-9
    for box in (model.bounds(), model.conservative_face_bounds(face), model.entity_bounds_many([('face', face)])[0]):
        assert box[5] > 9/128
    assert model.spatial_candidates(*INSIDE, kinds=('face',)) == (('face', face),)
    volume = BoxVolume(*INSIDE)
    for _ in range(2):                                          # alone, and beside a plate that the box does cut
        with pytest.raises(GeometryError, match=f'VOLUME_SURFACE_UNSUPPORTED: face {face}: a volume cut {UNAVAILABLE}'):
            plan_volume_cut(model, volume)
        plate = model.add_plate(points(model, (.4, .1, .06), (.6, .1, .06), (.6, .3, .06), (.4, .3, .06)))
    with pytest.raises(GeometryError, match=UNAVAILABLE):
        find_coplanar_overlaps(model, [face, plate])
    # a caller that gives corners by hand does not get the answer of a flat patch
    domain = MaterialDomain.from_model(model, plate)
    corners = [model.vertex_position(model.oriented_start_vertex(use)) for use in model.faces[face].loop]
    refuses(lambda: plane_boundary_contacts(model, face, corners, domain, 1e-9, lambda: None))
    far = model.add_plate(points(model, (5, 0, 0), (6, 0, 0), (6, 1, 0), (5, 1, 0)))
    assert plan_volume_cut(model, BoxVolume((5.2, .2, -1), (5.8, .8, 1))).operand_faces == (far,)


def test_a_volume_far_from_the_origin_of_its_frame():
    """Rounded, the box of the whole face lies one unit outside this volume. Exactly, a point of the face lies inside."""
    model = GeometryModel()
    face = add_face(model, True)
    turn, shift = .5**.5, 6369051672525770.
    volume = BoxVolume((-9007199254740987., -20., -.1), (-9007199254740986., 20., .1),
                       ((turn, -turn, 0., shift), (turn, turn, 0., shift), (0., 0., 1., 0.), (0., 0., 0., 1.)))
    x, y = Q(19, 20)-Q(shift), Q(1, 4)-Q(shift)
    assert volume.lower[0] < (x+y)/(2*Q(turn)) < volume.upper[0] and model.face_contains_uv(face, (Q(19, 20), Q(1, 4)))
    with pytest.raises(GeometryError, match='a volume cut is not available'):
        plan_volume_cut(model, volume)
    # a point of the face within the tolerance of each side of a corner, further from the corner itself; and a box whose
    # rotation is a rotation only to 4e-13, so far away that the two directions of its transform differ by 0.4 mm
    skewed = ((1+4e-13, 0., 0., 1e9), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    for volume, point in ((BoxVolume((0., 0., -.1), (1., 1., .1), ((turn, -turn, 0., 1+turn+1.2e-9), (turn, turn, 0., .1-turn),
                                                                   (0., 0., 1., 0.), (0., 0., 0., 1.))), (1., .1, 0.)),
                          (BoxVolume((-1e9-1, -1., -.1), (-1e9, 1., .1), skewed), (1e-5, .1, 0.))):
        assert volume.classify(point, 1e-9) != 'outside'              # both points lie on the straight edge or inside
        with pytest.raises(GeometryError, match='a volume cut is not available'):
            plan_volume_cut(model, volume)
    # further away than the tolerance along a direction that is no axis of the model
    turned = ((turn, -turn, 0., 0.), (turn, turn, 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    for lower, reached in ((1.2, True), (1.5, False)):            # the box of the face ends at (1 + 3/8) / sqrt 2 = 0.972
        volume = BoxVolume((lower-.5, -1., -.1), (lower+1., 1., .1), turned)
        with pytest.raises(GeometryError, match='a volume cut is not available' if reached else 'VOLUME_EMPTY'):
            plan_volume_cut(model, volume)


def test_the_routines_behind_a_query_do_not_decide_either(cases):
    """Also where the boxes alone would show that nothing meets."""
    for case in cases:
        model, values = case.arguments()
        face, handle = case.face, values['handle']
        line = model.add_line(*points(model, (0, .2, 1), (1, .2, 1)))
        plate = model.handle('face', model.add_plate(points(model, (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))))
        results = [curved_intersections.qualified_curve_face(model, model.handle('edge', line), handle),
                   curved_intersections.qualified_face_face(model, plate, handle), query_intersection(model, plate, handle)]
        if case is cases[0]:
            assert results[0].kind is IntersectionKind.DISJOINT
            assert curved_intersections.edge_clear_of_face(model, line, face)
            continue
        results += [curved_intersections.qualified_face_face(model, handle, plate),
                    bounded_nurbs.query_pair(model, plate, handle, None),
                    nurbs_pair_imprint.query_pair(model, handle, plate, None)]
        for result in results:
            assert result.kind is IntersectionKind.UNCLASSIFIED and UNAVAILABLE in result.diagnostics[0]
        assert not curved_intersections.edge_clear_of_face(model, line, face)
        refuses(lambda: bounded_nurbs.plan_bounded(model, (handle, plate), IntersectionBatchPolicy()))   # noqa: B023
        refuses(lambda: nurbs_pair_imprint.candidate_pair(                       # noqa: B023
            model, (handle, plate), IntersectionBatchPolicy(), None, require_cells=False))
        refuses(lambda: stage_bounded(model, plate.id, face, None, None, None, None))                    # noqa: B023


def test_one_such_face_does_not_stop_a_question_about_the_whole_model():
    """The boxes of all faces are apart; beside the new face that is just not known."""
    for curved in (False, True):
        model = GeometryModel()
        add_face(model, curved)
        model.add_plate(points(model, (0, 0, 9), (1, 0, 9), (1, 1, 9), (0, 1, 9)))
        assert disjoint_plane_nurbs_faces(model) is not curved


def test_a_plane_that_misses_the_face_does_not_split_it():
    above = Plane((0, 0, 1), (1, 0, 0), (0, 1, 0))
    for curved in (False, True):
        model = GeometryModel()
        face = add_face(model, curved)
        if curved:
            refuses(lambda: plan_plane_split(model, [face], above))              # noqa: B023
        else:
            assert plan_plane_split(model, [face], above).negative_faces == (face,)


def test_four_corners_do_not_open_the_face(cases):
    model, _values = cases[1].arguments()
    face = cases[1].face
    model.set_face_corners(face, (0, 1, 2, 3))
    refuses(lambda: split_face_at(model, face, 0, .5))
    refuses(lambda: strip_face(model, face, 1, 3))
    refuses(lambda: model.face_point(face, .5, .1))


# ------------------------------------------------------------------ selections


def quantity(value, unit='m'):
    return {'value': value, 'unit': unit}


def test_a_selection_by_area_or_centroid_names_the_face_as_undecided():
    model = GeometryModel()
    new, twin = add_face(model, True), add_face(model, False)           # areas 7/24 and 3/8, centroids y = 83/560 and 3/16
    plate = model.add_plate(points(model, (5, 0, 0), (7, 0, 0), (7, 1, 0), (5, 1, 0)))
    large = {'area': {'min': quantity(.2, 'm^2')}}
    high = {'centroid_axis': {'axis': 'y', 'min': quantity(.18), 'max': quantity(.2)}}
    vast, faces = {'area': {'min': quantity(1., 'm^2')}}, {'kind': 'face'}

    def select(where, order='handle', cardinality=None):
        spec = {'protocol_version': 1, 'request_id': 'r', 'model_id': str(model.model_id), 'expected_revision': model.revision,
                'where': where, 'order_by': order, **({} if cardinality is None else {'expected_cardinality': cardinality})}
        found = select_entities(model, spec)
        return [item.handle.id for item in found.entities], ' '.join(found.diagnostics)
    named = f' whether they are selected: face {new}. Box, '
    for where, expected, undecided in [
            (large, [twin, plate], True), ({'not': large}, [], True), (high, [twin], True), ({'not': high}, [plate], True),
            ({'all': [large, vast]}, [plate], True), ({'any': [vast, high]}, [twin, plate], True),
            ({'any': [large, faces]}, [new, twin, plate], False), ({'all': [large, {'not': faces}]}, [], False),
            ({'not': {'not': vast}}, [plate], True), (faces, [new, twin, plate], False)]:
        found, words = select({'all': [faces, where]})
        assert found == expected, where
        assert words.startswith('left out, ') and named in words if undecided else words == '', where
    for order in ('area', 'centroid'):
        found, words = select(faces, order)
        assert found[-1] == new and words.startswith(f'placed last, without a known {order}: face {new}. ')
    assert select(faces, 'bounds')[1] == ''
    # a number of entities that is asked for is only confirmed when the undecided ones cannot change it
    assert select(large, cardinality=[2, 3])[0] == [twin, plate] and select(large, cardinality=[1, 5])[0] == [twin, plate]
    for wrong in ([2, 2], [3, 3]):
        with pytest.raises(AutomationError, match='left out, .*: face 1. Box'):
            select(large, cardinality=wrong)
    # a number that is wrong however the undecided ones turn out: the refusal still names them
    for where, wrong, count, code in ((large, [0, 1], 2, 'AMBIGUOUS_SELECTION'), (large, [4, 5], 2, 'CARDINALITY_MISMATCH'),
                                      ({'all': [large, vast]}, [3, 9], 1, 'CARDINALITY_MISMATCH')):
        with pytest.raises(AutomationError, match=f'returned {count}; expected {wrong[0]}..{wrong[1]}; left out, .*: face {new}. Box') as info:
            select({'all': [faces, where]}, cardinality=wrong)
        assert info.value.code == code and info.value.details['undecided'] == 1
    with pytest.raises(AutomationError, match=r'returned 3; expected 1\.\.2$') as info:       # nothing undecided: the text of main
        select(faces, cardinality=[1, 2])
    assert info.value.details == {'actual': 3, 'minimum': 1, 'maximum': 2}
    summary = summarize_entity(model, model.handle('face', new), detail=True).measurements
    assert not set(summary) & {'area', 'centroid'}
    assert {'area', 'centroid'} <= set(summarize_entity(model, model.handle('face', twin), detail=True).measurements)


def test_a_command_does_not_act_on_an_undecided_selection():
    from types import SimpleNamespace
    model = GeometryModel()
    model.add_sheet([add_face(model, True)])
    plate = model.add_plate(points(model, (5, 0, 0), (7, 0, 0), (7, 1, 0), (5, 1, 0)))
    batch = SimpleNamespace(request_id='r', model_id=model.model_id, expected_revision=model.revision)

    def take(where):
        return _selector(model, batch, {'where': where, 'expected_cardinality': [1, 9]}, command='delete')
    with pytest.raises(AutomationError, match='left out, .*: face 1, sheet 1. Box'):
        take({'all': [{'kind': ['face', 'sheet']}, box((0, 0, -1), (6, 1, 1))]})
    assert take({'handle': {'model_id': str(model.model_id), 'kind': 'face', 'id': plate}}) == (model.handle('face', plate),)


def choose(model, where, order='handle'):
    """What a selection returns, and what it says about the rest."""
    found = select_entities(model, {
        'protocol_version': 1, 'request_id': 'r', 'model_id': str(model.model_id), 'expected_revision': model.revision,
        'where': where, 'order_by': order})
    return [item.handle.key for item in found.entities], ' '.join(found.diagnostics)


def box(low, high, frame='model_local', unit='m'):
    return {'aabb': {key: {**quantity(list(place), unit), 'frame': frame} for key, place in (('min', low), ('max', high))}}


def owned(model, faces, **more):
    """A part with one sheet of the faces, that need not touch each other."""
    part = model.add_part()
    return part, model.add_sheet(faces, part_id=part, policy=SheetTopologyPolicy(
        connectivity=ConnectivityPolicy.ALLOW_DISCONNECTED), **more)


def test_what_contains_the_face_is_as_undecided_as_the_face():
    model = GeometryModel()
    face = add_face(model, True)                                        # in the plane z = 0, over x = 0..1, y = 0..3/8
    part, sheet = owned(model, [face])
    use, = model.sheets[sheet].face_use_ids
    plate = model.add_plate(points(model, (5, 0, 0), (7, 0, 0), (7, 1, 0), (5, 1, 0)))
    ordinary = {'face': plate, 'sheet': owned(model, [plate])[1]}
    middle = {'centroid_axis': {'axis': 'x', 'min': quantity(.49), 'max': quantity(.51)}}
    away = {'centroid_axis': {'axis': 'x', 'min': quantity(1.01)}}
    for kind, new in (('face', face), ('sheet', sheet), ('part', part), ('face_use', use)):
        name = re.compile(rf'left out, .*: {kind} {new}\. ')
        for where in (middle, {'not': middle}, box((.4, .1, -.1), (.6, .2, .1)), box((-9, -9, -9), (2, 2, 2)),
                      box((1+1e-7, 0, 0), (2, 1, 1))):                  # the last one is outside, but only just
            chosen, words = choose(model, {'all': [{'kind': kind}, where]})
            assert (kind, new) not in chosen and name.search(words), (kind, where)
        for where in (away, box((1.001, 0, 0), (9, 1, 1))):
            chosen, words = choose(model, {'all': [{'kind': kind}, where]})
            assert (kind, new) not in chosen and not words
            if kind in ordinary:
                assert chosen == [(kind, ordinary[kind])]
        assert 'centroid' not in summarize_entity(model, model.handle(kind, new), detail=True).measurements
        chosen, words = choose(model, {'kind': kind}, 'centroid')
        assert chosen[-1] == (kind, new) and f'placed last, ' in words and f': {kind} {new}. ' in words
    # main knows the area of a face only: an ordinary sheet is not selected by it, and one with the new face is undecided
    large = {'area': {'min': quantity(.1, 'm^2')}}
    for where, expected in ((large, []), ({'not': large}, [('sheet', ordinary['sheet'])])):
        chosen, words = choose(model, {'all': [{'kind': 'sheet'}, where]})
        assert chosen == expected and f': sheet {sheet}. ' in words
    chosen, words = choose(model, {'kind': 'sheet'}, 'area')
    assert chosen == [('sheet', sheet), ('sheet', ordinary['sheet'])] and f'placed last, without a known area: sheet {sheet}. ' in words


def test_the_margin_counts_coordinates_and_sizes():
    """1e-6 of the largest number: the size of the box asked for here, 20 m with coordinates of 10 m, so 2e-5 m."""
    model = GeometryModel()
    face = add_face(model, True)
    for height_, clear in ((1.5e-5, False), (2.5e-5, True)):
        low, high = (0., -10., height_), (1., 10., height_+1e-6)
        chosen, words = choose(model, {'all': [{'kind': 'face'}, box(low, high)]})
        assert not chosen and (not words if clear else f': face {face}. ' in words)
        with pytest.raises(GeometryError, match='VOLUME_EMPTY' if clear else 'a volume cut is not available'):
            plan_volume_cut(model, BoxVolume(low, high))


def test_the_margin_counts_the_far_end_after_a_move():
    """The face lies over x = 0..1, and over 1..2 after the move: the margin is 2e-6 m, not the 1e-6 m of its size."""
    model = GeometryModel()
    face = add_face(model, True)
    model.set_document_settings(coordinate_transform=((1., 0., 0., 1.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))
    back = ((1., 0., 0., -1.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    for height_, clear in ((1.6e-6, False), (2.5e-6, True)):
        low, high = np.asarray((1.05, .05, height_)), np.asarray((1.1, .1, height_+1e-7))
        chosen, words = choose(model, {'all': [{'kind': 'face'}, box(low, high, 'world')]})
        assert not chosen and (not words if clear else f': face {face}. ' in words)
        point = {'point': {**quantity([1.05, .05, height_]), 'frame': 'world'}, 'max_distance': quantity(0.), 'limit': 5}
        if clear:
            assert choose(model, {'nearest': point}) == ([], '')
        else:
            refuses(lambda: choose(model, {'nearest': point}))                   # noqa: B023
        with pytest.raises(GeometryError, match='VOLUME_EMPTY' if clear else 'a volume cut is not available'):
            plan_volume_cut(model, BoxVolume(low, high, back))


def test_a_sheet_with_the_face_far_away_has_no_known_centroid():
    """Its centroid depends on the face wherever that lies; the plates of the sheet keep their answer."""
    model = GeometryModel()
    face = add_face(model, True)
    plate = model.add_plate(points(model, (5, 0, 0), (7, 0, 0), (7, 1, 0), (5, 1, 0)))
    _part, sheet = owned(model, [face, plate])
    at_plate = {'centroid_axis': {'axis': 'x', 'min': quantity(5.9), 'max': quantity(6.1)}}
    chosen, words = choose(model, {'all': [{'kind': ['face', 'sheet']}, at_plate]})
    assert chosen == [('face', plate)] and f': sheet {sheet}. ' in words


def test_a_long_list_of_undecided_entities_says_how_many_are_not_named():
    model = GeometryModel()
    face = add_face(model, True)
    for _ in range(20):
        owned(model, [face])
    chosen, words = choose(model, {'all': [{'kind': ['face', 'sheet']}, box((0, 0, -1), (1, 1, 1))]})
    assert not chosen and words.count('sheet ') == 19 and f'face {face}, sheet 1, ' in words
    assert 'sheet 19, and 1 more that is not named here (21 in all). Box' in words


def test_an_ordinary_plate_gives_its_sheet_the_answer_of_main():
    """The box asked for begins at the plate's edge x = 5.05, with the rounding of the kernel and not exactly."""
    answers = []
    for curved in (False, True):
        model = GeometryModel()
        new = add_face(model, curved)
        model.set_document_settings(coordinate_transform=((3., 0., 0., 1e6), (0., 3., 0., 0.), (0., 0., 3., 0.), (0., 0., 0., 1.)))
        plate = model.add_plate(points(model, (4.05, 0, 0), (5.05, 0, 0), (5.05, 1, 0), (4.05, 1, 0)))
        _part, sheet = owned(model, [new, plate])
        assert (Q(1000015.15)-10**6)/3 > Q(5.05)
        at_plate = box((1000015.15, 0, -1), (1000020., 1, 1), 'world')
        for where in ({'all': [{'kind': ['face', 'sheet']}, at_plate]}, {'all': [at_plate, {'not': {'kind': 'edge'}}, {'not': {
                'kind': 'vertex'}}, {'any': [{'kind': 'face'}, {'kind': 'sheet'}]}]}):
            answers.append(choose(model, where))
            assert answers[-1] == ([('face', plate), ('sheet', sheet)], '')
        # between the two faces: main takes the box round both, of which the new one is only known by its bounds
        between = {'all': [{'kind': ['face', 'sheet']}, box((1000006., 0, -1), (1000009., 1, 1), 'world')]}
        chosen, words = choose(model, between)
        assert (chosen, words) == ([('sheet', sheet)], '') if not curved else not chosen and f': sheet {sheet}. ' in words


def test_a_distance_exactly_at_the_limit():
    model = GeometryModel()
    model.set_document_settings(units='mm')
    face = add_face(model, True)
    assert model.face_contains_uv(face, (.5, .1)) and 15.7*.001/.001 < 15.7

    def nearest(distance, z=15.7):
        return choose(model, {'nearest': {'point': {**quantity([.5, .1, z], 'mm'), 'frame': 'model_local'},
                                          'max_distance': quantity(distance, 'mm'), 'limit': 5}})
    for distance, z in ((15.7, 15.7), (15.7-1e-6, 15.7), (0., 0.), (20., 15.7)):
        refuses(lambda: nearest(distance, z))                                    # noqa: B023
    assert nearest(15.6) == nearest(0., .001) == ([], '')
    plate = model.add_plate(points(model, (0, 0, 20), (1, 0, 20), (1, 1, 20), (0, 1, 20)))
    assert ('face', plate) in nearest(10.)[0]


def test_a_selection_far_from_the_origin_is_undecided():
    """Between the frames of the world and of the model, a box rounded to nearest lies beside a point that is in it."""
    far = 2.**53
    model = GeometryModel()
    face = add_face(model, True)
    model.set_document_settings(coordinate_transform=((12., 64., 0., far), (0., 8., 0., -far), (0., 0., 1., 0.), (0., 0., 0., 1.)))
    _part, sheet = owned(model, [face])
    # the point (3/8, 17/128) of the face: x = far + 13, y = -far + 1 + 1/16, both inside the box
    asked = box((far+12, -far+1, -1.), (far+14, -far+2, 1.), 'world')
    u, v = Q(3, 8), Q(17, 128)
    assert far+12 < Q(far)+12*u+64*v < far+14 and -Q(far)+1 < -Q(far)+8*v < -Q(far)+2 and model.face_contains_uv(face, (u, v))
    for kind, new in (('face', face), ('sheet', sheet)):
        for where in ({'all': [{'kind': kind}, asked]}, {'all': [asked, {'any': [{'kind': kind}]}]}):
            chosen, words = choose(model, where)
            assert not chosen and f': {kind} {new}. ' in words
    refuses(lambda: choose(model, {'nearest': {'point': {**quantity([far+12, -far+1, 0.]), 'frame': 'world'},
                                               'max_distance': quantity(1e-3), 'limit': 5}}))


def test_a_transform_that_is_not_exactly_affine_decides_nothing():
    """The kernel takes a last row that is (0, 0, 0, 1) only within 1e-8; far away the division by it moves the face."""
    model = GeometryModel()
    face = add_face(model, True)
    away = {'all': [{'kind': 'face'}, box((50, 0, 0), (60, 1, 1), 'world')]}
    for last, decided in (((0., 0., 0., 1.), True), ((1e-12, 0., 0., 1.), False)):
        model.set_document_settings(coordinate_transform=((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), last))
        chosen, words = choose(model, away)
        assert not chosen and (not words if decided else f': face {face}. ' in words)


def test_the_provider_passes_on_what_is_undecided(tmp_path):
    from anygeometry import write_geometry
    from anygeometry.mcp_provider import provider
    model = GeometryModel()
    face = add_face(model, True)
    plate = model.add_plate(points(model, (5, 0, 0), (7, 0, 0), (7, 1, 0), (5, 1, 0)))
    write_geometry(tmp_path/'both.json', model)
    session = provider().open({'resolve_read': lambda path: tmp_path/path, 'resolve_write': lambda path, **_: tmp_path/path})
    session.call('open', {'path': 'both.json'})
    faces = session.call('select', {'where': {'kind': 'face'}})
    assert faces['total'] == 2 and 'undecided' not in faces
    large = session.call('select', {'where': {'all': [{'kind': 'face'}, {'area': {'min': quantity(.1, 'm^2')}}]}})
    assert large['total'] == 1 and f': face {face}. ' in large['undecided'][0] and plate != face
    session.close()


# ------------------------------------------------------------------ the public functions of the single modules


def module_functions():
    """What the package does not pass on, by module. The ``r4_`` modules are left out.

    They start from a cylinder, a cone or a plane.
    """
    found = {}
    known = {id(function) for function in PUBLIC.values()}
    for module in pkgutil.walk_packages(anygeometry.__path__, 'anygeometry.'):
        path = module.name.split('.')[1:]
        if any(part.startswith(('_', 'r4_')) for part in path):
            continue
        for name, function in inspect.getmembers(importlib.import_module(module.name), inspect.isfunction):
            if name[0] != '_' and function.__module__ == module.name and id(function) not in known and reaches_a_model(function):
                found['.'.join((*path, name))] = function
    return found


MODULE = module_functions()
# Records, structure and boxes; answers about edges; "not mine"; reports that are looked at below or by the first test.
MODULE_KNOWN = names("""
    arrangement_geometry.freeze_edge audit_parallel.strict_audit_parallel automation.selection.describe_entities
    automation.selection.describe_model automation.selection.summarize_entity
    batch_intersections.intersection_planning_record bounded_nurbs.handles_bounded bounded_nurbs.query_pair
    chains.chain_breaks chains.chain_point chains.sample_chain cleaner.review_geometry
    cleaner_diagnostics.diagnose_geometry curved_intersections.edge_clear_of_face
    curved_intersections.qualified_curve_face curved_intersections.qualified_face_face
    curves.has_certified_boundary curves.has_in_plane_curves existing_material_preparation.eligible
    existing_material_preparation.neighbour_edges existing_material_preparation.neighbour_groups
    existing_material_preparation.try_plan_existing extruded_supports.extruded_support
    face_check_memory.checking_faces_once
    face_moments.has_hole_directions face_moments.winding_with_outer in_plane_curves.chart_box
    interchange.face_support_for_interchange interior_edges.validate_interior_edges
    joint_edges.declare_joint_edge material_pair.pair_plan_operands model_transport.capture_model_transfer
    native_support_snapshots.capture_material_validation_read_pin
    native_support_snapshots.capture_native_supports nurbs_intersection_faces.is_curve_trimmed_face
    nurbs_curve_faces.validate_curve_trimmed_face nurbs_intersection_faces.has_intersection_edges
    nurbs_intersection_faces.validate_intersection_face nurbs_pair_imprint.handles_pair
    nurbs_pair_imprint.query_pair nurbs_runtime_binding.validate_model_curve_runtimes
    nurbs_section_faces.has_section_edges nurbs_section_faces.validate_nurbs_section_face
    nurbs_sweep_chart.source_sweep_chart_model plane_section_plate.validate_complete_path_face
    plate_joint_memory.proven_joint
    section_audit.edge_edge section_audit.edge_face section_audit.face_face section_audit.plane_faces
    section_audit.shell_faces section_audit.vertex_face section_faces.has_section_edges section_faces.loop_area
    section_faces.validate_plane_section_face solid_regions.validate_regions
    tensor_interfaces.disjoint_plane_nurbs_faces tensor_interfaces.tensor_boundary_contacts
    translational_imprint.query_translational_ring_preparation
    """)
MODULE_REFUSES = names("""
    bounded_nurbs.plan_bounded edge_attachment_remapping.split_edge_attachments face_measures.face_area_centroid
    hydrostatics.float_at hydrostatics.hydrostatics material_pair.domains_for_pair
    measure_exact.exact_distance measure_exact.exact_normal measure_sampled.sampled_distance measure_sampled.sampled_normal
    material_pair.query_exact_pair oriented_normals.flat_face_normal oriented_normals.oriented_face_normal
    separating_plane_certificate.face_record_from_model shell_volume.closed_shell
    shell_volume.enclosed_volume
    """)
# They need a plan, a domain, a proof or another object that a refused function makes, or refuse the twin with these
# arguments too. Volume cuts, selections, display and moments are called on their own below.
MODULE_OTHERS = names("""
    bounded_cut_graph.stage_bounded bounded_cut_graph.tag_auxiliary several_plates.stage_several shared_vertex_seams.trace_vertices
    bounded_nurbs.call_note closed_section_cuts.find_rings closed_section_cuts.plan_after_refusal
    attachment_remapping.capture_face_attachments attachment_remapping.remap_face_attachments
    attachment_stations.certified_angular_attachment_station
    attachment_stations.certified_tangent_attachment_station attachment_stations.has_qualified_vertex_attachment
    attachment_stations.outline_station attachment_stations.require_route_station audit.run_audit automation.planning.apply_plan
    automation.planning.execute_query automation.planning.plan_commands automation.selection.select_entities
    boundary_contacts.bilinear_boundary boundary_contacts.plane_boundary_contacts
    bounded_cut_cells.complete_tips bounded_cut_cells.extract_plate_cells bounded_cut_cells.split_edge_at_vertex
    bounded_cut_cells.split_edge_new_vertex bounded_cut_cells.split_generated_edge
    bounded_cut_graph.clearance_gate bounded_cut_graph.plate_roots bounded_cut_graph.vertex_in_root_enclosure
    bounded_nurbs.apply_bounded cleaner.apply_repair cleaner.propose_repair cleaner.validate_repair_plan
    closure_source.qualify_model_closure_source curved_intersections.qualified_curve_curve
    cylinder_angular_lifts.query_cylinder_straight_ruling_lift
    cylinder_angular_lifts.validate_cylinder_straight_ruling_lift_binding
    cylinder_boundary_correspondence.query_prepared_cylinder_boundary_correspondence
    cylinder_boundary_correspondence.validate_prepared_cylinder_boundary_correspondence_binding
    cylinder_open_component.evaluate_cylinder_open_component_occurrences
    cylinder_open_component.query_cylinder_open_component
    cylinder_open_component.validate_cylinder_open_component_binding
    cylinder_ruling_batch.query_cylinder_ruling_batch
    cylinder_ruling_batch.validate_cylinder_ruling_batch_binding display_tessellation.display_rounding_allowance
    display_tessellation.edge_display_samples display_tessellation.face_display_mesh
    existing_material_preparation.apply_existing existing_material_preparation.prove_neighbours
    face_moments.face_moments face_moments.shell_moments
    floating_envelope.build_envelope floating_envelope.planar_boundary_vertex_ids floating_overlap.overlap_area
    floating_overlap.overlap_polygon hydrostatics.float_free_trim hydrostatics.gz_curve
    hydrostatics.hydrostatic_table in_plane_curves.certified_boundary in_plane_curves.local_plane
    in_plane_curves.loops_with_outer in_plane_curves.moment_boundary in_plane_curves.moment_chart
    in_plane_curves.validate_in_plane_face interior_edges.bind_interior_edge
    interior_edges.decode_interior_edges local_approximation_field.bind_local_approximation_field
    local_approximation_field.prepare_local_boundary_limit_query
    local_approximation_field.prepare_local_cell_limit_query
    local_approximation_field.query_local_approximation_field
    local_approximation_field.query_local_approximation_limit
    local_approximation_field.validate_local_approximation_allocation
    local_approximation_field.validate_local_approximation_field
    local_contact_transport.query_local_contact_exclusion local_contact_transport.query_local_contact_transport
    local_contact_transport.validate_local_contact_transport local_field_transport.query_local_field_transport
    local_field_transport.validate_local_field_transport local_sweep_plane_contact.certify_sweep_plane_window
    local_sweep_plane_contact.query_sweep_plane_section_law
    local_sweep_plane_contact.validate_sweep_plane_contact_stars
    local_sweep_plane_contact.validate_sweep_plane_section_law
    local_sweep_plane_contact.validate_sweep_plane_window loft.build_loft loft.loft_profile_options
    loft.loft_profiles_from_sketch loft_circles.build_circle_loft loft_circles.circle_options
    loft_circles.circle_profile material_pair.recovered_extrusion member_arrangements.plan_member_arrangements
    member_arrangements.touching_contacts
    measure_exact.exact_curve measure_exact.exact_region measure_exact.tolerance
    member_joints.declare_member_boundaries member_joints.declare_member_contacts
    nurbs_curve_faces.curve_trimmed_face_contains nurbs_intersection_faces.require_not_curve_trimmed
    nurbs_intersection_faces.loop_area nurbs_intersection_faces.qualify_closed_loop
    nurbs_intersection_faces.rectangle_loop nurbs_pair_imprint.candidate_pair
    nurbs_plane_arrangement.fragment_nurbs_plane nurbs_section_faces.chart_loop_area
    nurbs_sweep_chart.authored_query_uv
    nurbs_sweep_chart.chart_model nurbs_sweep_chart.install_sweep_chart plan_adoption.adopt_intersection_plan
    flat_plates.flat_plate plate_fields.plate_fields
    plane_section_plate.certify_trace_embedding plane_section_plate.fragment_plate plane_section_plate.loop_area
    plane_section_plate.plate_loops plane_section_plate.trace_cycles plane_section_plate.trace_in_plate
    plane_source_reference.planar_spline_controls
    prepared_material_curvilinear.query_prepared_material_boundary_chords
    prepared_material_curvilinear.query_prepared_material_boundary_sampling
    prepared_material_curvilinear.validate_prepared_material_boundary_chords_binding
    prepared_material_curvilinear.validate_prepared_material_boundary_sampling_binding
    prepared_material_curvilinear.validate_prepared_material_curvilinear_cells
    prepared_material_curvilinear.validate_prepared_material_curvilinear_cells_binding
    r3_source_stations.certify_axis_normal_trace section_faces.decide_with_pieces
    shell_detail.derive_shell_detail_box sketch_entities.materialize_entities solid_regions.add_prism
    solid_regions.decode_regions solid_regions.regenerate_prism solid_regions.region_snapshot
    source_cell_complex.certify_source_cells translational_imprint.clone_translational_ring_prepared_geometry
    translational_imprint.imprint_translational_ring_plane volume_cut.apply_volume_cut
    volume_cut.plan_volume_cut
    """)


def test_the_search_for_readers_follows_every_way_to_pass_a_model():
    sources = {'p.a': 'def reads(m, f): return m.faces[f]', 'p.b': """
from . import a
from .a import reads as r
def by_name(x, f): return r(f=f, m=x)
def by_module(x, f): return a.reads(x, f)
def renamed(x, f):
    work = other = x or None
    return other.faces[f]
def walrus(x, f): return reads_later(y) if (y := x) else 0
def reads_later(z): return getattr(z, 'edges')
def innocent(x, f): return len(x) + f
""", 'p.sub.c': """from p.a import reads as r
import p.a, p.b as other
def absolute(x, f): return r(x, f)
def dotted(x, f): return p.a.reads(x, f)
def aliased(x, f): return other.by_name(x, f)
def foreign(x, f): return p.c.reads(x, f)
"""}
    assert readers_of_a_model(sources) == {('p.a', 'reads', 'm'), ('p.b', 'reads_later', 'z'), *(
        ('p.b', name, 'x') for name in ('by_name', 'by_module', 'renamed', 'walrus')), *(
        ('p.sub.c', name, 'x') for name in ('absolute', 'dotted', 'aliased'))}


def test_a_new_function_of_a_module_must_be_placed():
    assert set(MODULE) == MODULE_KNOWN | MODULE_REFUSES | MODULE_OTHERS
    assert len(MODULE) == len(MODULE_KNOWN)+len(MODULE_REFUSES)+len(MODULE_OTHERS)


# What a routine takes for a face, by the name of the argument, and those that do not say first that such a face is not available.
SLOTS = names('face face_id authored_face_id old_face parent plane_face plate plate_face plate_id prepared_face')
OTHER_SLOTS = {name: words for words, group in {
    # a record of the face, or whether it is of a kind that it is not
    'a kind or a record': """curves.has_certified_boundary curves.has_in_plane_curves extruded_supports.extruded_support
        attachment_stations.has_qualified_vertex_attachment attachment_remapping.capture_face_attachments
        attachment_remapping.remap_face_attachments face_moments.has_hole_directions face_moments.winding_with_outer
        in_plane_curves.chart_box interchange.face_support_for_interchange nurbs_intersection_faces.is_curve_trimmed_face
        nurbs_intersection_faces.has_intersection_edges nurbs_section_faces.has_section_edges section_faces.has_section_edges
        nurbs_sweep_chart.source_sweep_chart_model nurbs_sweep_chart.authored_query_uv""",
    # the checks of a face, and what says "not decided"
    'a check or undecided': """curved_intersections.edge_clear_of_face curved_intersections.qualified_curve_face
        nurbs_curve_faces.validate_curve_trimmed_face nurbs_curve_faces.curve_trimmed_face_contains
        nurbs_intersection_faces.validate_intersection_face nurbs_section_faces.validate_nurbs_section_face
        plane_section_plate.validate_complete_path_face section_audit.edge_face section_audit.vertex_face
        section_faces.validate_plane_section_face""",
    # only planes, cylinders, facets, declared sweeps or a receipt of this package: refused with their own error
    'its own error': """attachment_stations.certified_angular_attachment_station
        attachment_stations.certified_tangent_attachment_station attachment_stations.require_route_station
        cylinder_angular_lifts.query_cylinder_straight_ruling_lift
        cylinder_boundary_correspondence.query_prepared_cylinder_boundary_correspondence display_tessellation.face_display_mesh
        floating_envelope.planar_boundary_vertex_ids local_approximation_field.query_local_approximation_limit
        local_contact_transport.query_local_contact_exclusion local_sweep_plane_contact.certify_sweep_plane_window
        local_sweep_plane_contact.query_sweep_plane_section_law nurbs_sweep_chart.chart_model
        nurbs_sweep_chart.install_sweep_chart shell_detail.derive_shell_detail_box
        translational_imprint.imprint_translational_ring_plane""",
}.items() for name in group.split()}


def test_a_routine_refuses_the_face_in_every_place_before_it_reads_anything_else():
    """Such a face where a face goes, and nothing at all for the rest: only a refusal at the entry can tell."""
    source, seen = GeometryModel(), set()
    face = add_face(source, True)
    for name, function in MODULE.items():
        arguments = inspect.signature(function).parameters
        for slot in SLOTS & set(arguments):
            seen.add(name)
            if name in OTHER_SLOTS:
                continue
            model = source.clone()
            values = {other: model if other in {*MODELS, 'candidate'} else None for other, item in arguments.items()
                      if item.default is inspect.Parameter.empty}
            record = function.__module__.rpartition('.')[2] == 'in_plane_curves' and slot == 'face' or name in (
                'plane_section_plate.plate_loops', 'nurbs_intersection_faces.require_not_curve_trimmed')
            if name == 'bounded_cut_graph.stage_bounded' and slot == 'plate':
                values['parent'] = model.add_plate(points(model, *((x, y, 0) for x, y in ((5, 0), (6, 0), (6, 1), (5, 1)))))
            with pytest.raises(CurveTrimmedFaceUnavailable, match='not available yet for a face trimmed by surface'):
                function(**{**values, slot: model.faces[face] if record else face})
                pytest.fail(f'{name}({slot}) went on')
    assert set(OTHER_SLOTS) <= seen


def call_module(name, case):
    model, values = case.arguments()
    values.update(qualification=None, first_id=case.face, second_id=case.plate, vertex_id=1,
                  edge_id=model.faces[case.face].loop[0].edge,
                  vertex=model.oriented_start_vertex(model.faces[case.face].loop[0]),
                  policy=IntersectionBatchPolicy(), faces=[case.face], handles=values['operands'],
                  volume=1., u=.5, v=.5)
    kinds = {case.face}, {model.faces[case.face]}, {values['handle']}
    for (face,) in kinds:                                 # an id, a record or a handle: each module has its own way
        given = {**values, **dict.fromkeys(('face', 'first', 'face_id'), face)}
        keywords = {key: given[key] for key, item in inspect.signature(MODULE[name]).parameters.items()
                    if item.default is item.empty and item.kind is not item.VAR_KEYWORD}
        try:
            return MODULE[name](**keywords)
        except (TypeError, AttributeError, KeyError) as error:
            failure = error
    raise failure


@pytest.mark.parametrize('name', sorted(MODULE_REFUSES))
def test_functions_of_modules_that_refuse(cases, name):
    refuses(lambda: call_module(name, cases[1]))


@pytest.mark.parametrize('name', sorted(MODULE_KNOWN))
def test_functions_of_modules_that_are_known_to_read_the_face(cases, name):
    answer = call_module(name, cases[1])
    if isinstance(answer, IntersectionResult):
        assert answer.kind is IntersectionKind.UNCLASSIFIED
    elif name.startswith('audit'):
        assert not answer.clean and not answer.certifiable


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
    other = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                         (((-1., -.25, -1.), (2., -.25, -1.)), ((-1., 1.25, 2.), (2., 1.25, 2.))))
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
    refuses(lambda: plan_intersections(model, [model.handle('sheet', model.add_sheet([face])), *far],
                                       policy=IntersectionBatchPolicy()))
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


def test_the_pair_tests_of_the_audit_do_not_decide_a_plate_or_a_line_beside_the_face(cases):
    """A vertex 3 above the face is clear of it: that is decided."""
    twin, case = cases
    for subject, decided in ((twin, {0, 1, 2, 3}), (case, {1})):
        model, _values = subject.arguments()
        far = model.add_line(*points(model, (.3, .1, 3), (.3, .1, 4)))
        corner = model.edges[far].start
        plate = model.add_plate(points(model, (0, 0, 5), (1, 0, 5), (1, 1, 5)))
        found = [edge_face(model, far, subject.face, 1e-9), vertex_face(model, corner, subject.face, 1e-9),
                 face_face(model, subject.face, plate, 1e-9), face_face(model, plate, subject.face, 1e-9)]
        assert set(found) <= {True, None} and found[1] is True
        assert {k for k, answer in enumerate(found) if answer} <= decided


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
    bounded_cut_cells._boundary_edges cleaner._polygon_data closed_section_cuts._own_coordinates closed_section_cuts._require_carried_shell curves.has_certified_boundary curves.has_in_plane_curves
    existing_material_preparation.neighbour_edges
    extruded_supports.extruded_support face_measures._loops face_moments._chart_box face_moments.has_hole_directions
    face_moments.winding_with_outer hydrostatics._hull_points interior_edges._coalesced_trim
    interior_edges._face_boundary_checksum intersections._face_length_scale intersections._face_plane
    model._material_domain_inputs native_support_snapshots._translation_snapshot nurbs_curve_faces._require_valid
    nurbs_curve_faces._is_checked_form
    nurbs_intersection_faces.has_intersection_edges nurbs_intersection_faces.validate_intersection_face
    nurbs_section_faces.has_section_edges nurbs_section_faces.validate_nurbs_section_face
    nurbs_sweep_chart.source_sweep_chart_model plane_section_plate.validate_complete_path_face
    r4_cone_interior.replay_cone_graph_child r4_cylinder_tangent_point._plate_region r4_loop_cover.face_content
    r4_orthogonal_trim.certificate_for_loops r4_periodic_chart.validate_authored_angular_face
    section_audit._face_chart_box
    r4_periodic_chart.validate_periodic_face r4_rational_child.certificate_if_applicable r4_skew_incidence._boundary_vertices
    r4_trim_membership.certificate_for r4_walk_tree._content section_faces.has_section_edges
    section_faces.validate_plane_section_face shared_vertex_seams._corners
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
