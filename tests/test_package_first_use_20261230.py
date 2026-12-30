"""Modules that the planner's own processes never need are loaded on first use of one of their names (planner size, 2026-12-30).

``import anygeometry`` loaded 48 modules that no planning process can reach. The census of a planning process walked
and counted all of them: 119,844 nodes on main 177d7ac7, about 99,600 without them.
"""
import ast
import json
import os
import pathlib
import pickle
import subprocess
import sys

import pytest
from _planning_numpy_profile_contract import numpy_profile_test

import anygeometry

SRC = pathlib.Path(anygeometry.__file__).resolve().parents[1]
TABLE = dict(anygeometry._FIRST_USE)
NAMES = [name for names in TABLE.values() for name in names]

# What ``import anygeometry`` loads. Every module here is counted by the census of every planning process.
LOADED = set("""
    _budget_provenance _cert_exact_runtime _class_metadata _cross3 _curve_plane_contacts _curve_quadric_contacts
    _fixed_sums _imprint_surface_check _local_curvature _local_curve_geometry _planning_runtime_anchor
    _quadratic_source_cells _quadric_side_margin _r4_curve_face _translational_pairs algebraic_trim_span
    analytic_roots analytic_supports arrangement_geometry attachment_stations audit backend batch_intersections
    bezier_intersections branch_algebra branch_curves cancellation closure curve_parameter_matching
    curved_intersections curves cylinder_angular_lifts cylinder_charts cylinder_curve_events definition_binding
    entities errors exact_curves exact_levels exact_predicates extruded_chart extruded_supports extrusions
    features identity intersection_reuse intersections joint_edges line_ranges material_arrangement
    material_regions member_arrangements model native_support_snapshots nurbs nurbs_domain
    nurbs_intersection_curve nurbs_runtime_binding nurbs_surface_intersection nurbs_surface_intersection._atlas
    nurbs_surface_intersection._bernstein nurbs_surface_intersection._certificate
    nurbs_surface_intersection._coincidence nurbs_surface_intersection._continuation
    nurbs_surface_intersection._corner nurbs_surface_intersection._curve_bounds
    nurbs_surface_intersection._evaluate nurbs_surface_intersection._intervals
    nurbs_surface_intersection._records nurbs_surface_intersection._section_points
    nurbs_surface_intersection._source nurbs_surface_intersection._structural
    nurbs_surface_intersection._topology nurbs_surface_intersection.curve nurbs_surface_intersection.query
    nurbs_sweep_chart operations planar_exact planar_stations plane_nurbs plane_ruled plane_split policies
    polynomial_extrusion_support predicates prepared_material_curvilinear prepared_material_source_transfer
    quadric_algebra quadric_curves r3_source_stations r4_angular_loop r4_angular_patch r4_cylinder_ordering
    r4_default_ordering r4_native_partial_trim r4_oblique_cone_section r4_periodic_chart r4_plane_cylinder
    r4_published_span r4_support_events r4_trim_membership r4_unproved_answer rational_conic_span reference
    reference._buffers reference.analytic_surfaces reference.bspline reference.cover reference.surface
    reference.walk retained_cylinder_branch runtime_diagnostics same_support_material_relation serialization
    solid_regions source_tensor_chart spatial strict_audit structural support_curves surfaces tolerance
    transactions transforms translational_imprint trimmed_charts
""".split())
# What it loads on first use instead: ``anygeometry.<module>`` must keep working for all of them.
FIRST_USE = set("""
    approximation_scale authored_boundary_correspondence authored_boundary_stations authored_child_coverage
    authored_constraint_scope authored_curve_stations authored_domain_coverage authored_internal_stations
    authored_material_stations authored_partition_coverage authored_surface_evaluation chart_fingerprints
    closest_normals closure_source component_partition coordinates cylinder_open_component cylinder_patch
    edge_subcurve_preimages editing evaluation face_measures floating_overlap intersection_shares
    intersection_survey material_cell_coverage native_arc_parameter_maps native_arc_station_incidence
    native_material_reference_scope overlaps panel_pressure_projection prepared_face_preimages
    prepared_member_sheet_component prepared_member_sheet_network prepared_mixed_sheet_network prepared_model_scope
    prepared_partition_relation prepared_planar_member_sheet_network prepared_sheet_declaration
    prepared_sheet_joint_component prepared_vertex_preimages sketch sketch_cut sketch_entities sketch_references
    source_station_transport trim_domains wave_surface_clipping
""".split())
# The names of the table that are not in ``__all__``. Those that are, are looked up from there.
NOT_IN_ALL = set("""
    CylinderOpenComponentError CylinderOpenComponentErrorCode CylinderOpenComponentEvaluation
    CylinderOpenComponentResult evaluate_cylinder_open_component_occurrences qualify_model_closure_source
    query_cylinder_open_component validate_cylinder_open_component_binding
""".split())
WHAT_TO_DO = """
`import anygeometry` does not load the modules that this test lists.
  A new public name goes to one of two places in src/anygeometry/__init__.py:
  - its module is on LOADED here, or planning needs it: an ordinary import at the top (add a new module to LOADED);
  - no planning process needs its module (queries, editing, sketches, reports): the table _FIRST_USE and the same import
    in the `if TYPE_CHECKING:` block below it (add a new module to FIRST_USE here). test_no_planning_process_can_reach_a_module_of_the_table tells which it is.
  Afterwards: py -3.14 tools/planning_source_pins.py --repin anygeometry
"""


def _run(code, *arguments):
    env = dict(os.environ, PYTHONPATH=str(SRC))
    result = subprocess.run([sys.executable, '-c', code, *arguments], capture_output=True, text=True, env=env,
                            timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_the_package_loads_the_listed_modules_and_no_other():
    loaded = set(_run("import json, sys, anygeometry; "
                      "print(json.dumps([n[12:] for n in sys.modules if n.startswith('anygeometry.')]))"))
    # Where they are installed, the compiled parts are loaded as well.
    loaded = {name for name in loaded if not name.startswith(('_core', '_native', '_planning_native'))}
    assert loaded == LOADED, (f"{WHAT_TO_DO}\n  loaded, not listed: {sorted(loaded - LOADED)}"
                              f"\n  listed, not loaded: {sorted(LOADED - loaded)}")


def test_the_table_and_the_import_block_agree():
    tree = ast.parse((SRC / 'anygeometry' / '__init__.py').read_text(encoding='utf-8'))
    blocks = [node for node in tree.body if isinstance(node, ast.If)]
    assert len(blocks) == 1 and ast.unparse(blocks[0].test) == 'TYPE_CHECKING'
    declared = {}
    for node in blocks[0].body:
        assert isinstance(node, ast.ImportFrom) and node.level == 1 and all(a.asname is None for a in node.names)
        declared.setdefault(node.module, []).extend(a.name for a in node.names)
    assert declared == {module: list(names) for module, names in TABLE.items() if names}, WHAT_TO_DO
    assert len(NAMES) == len(set(NAMES)) and len(TABLE) == len(anygeometry._FIRST_USE)
    # A name that is also a module would mean one or the other, depending on what was used first.
    assert not set(NAMES) & {path.stem for path in (SRC / 'anygeometry').iterdir()}
    assert not set(TABLE) & LOADED


def test_no_module_or_name_is_lost_from_the_table():
    # A module that a change moves to the ordinary imports goes to LOADED; it may not disappear from both.
    assert set(TABLE) == FIRST_USE, WHAT_TO_DO
    assert set(NAMES) - set(anygeometry.__all__) == NOT_IN_ALL, WHAT_TO_DO


def test_every_public_name_is_there_and_stays_the_same_object():
    facts = _run(r'''
import json, sys, types
import anygeometry
table = dict(anygeometry._FIRST_USE)
early = [m for m in table if 'anygeometry.' + m in sys.modules]
listed = set(dir(anygeometry))
missing = [n for n in (*anygeometry.__all__, *table, *(n for names in table.values() for n in names)) if n not in listed]
before = dict(vars(anygeometry))
first = {n: getattr(anygeometry, n) for names in table.values() for n in names}
wrong = [n for m, names in table.items() for n in names if first[n] is not vars(sys.modules['anygeometry.' + m])[n]]
modules = [m for m in table if getattr(anygeometry, m) is not sys.modules['anygeometry.' + m]]
unbound = [n for n in first if vars(anygeometry).get(n) is not first[n]]
changed = [n for n, v in before.items() if vars(anygeometry)[n] is not v]
star = {}
exec('from anygeometry import *', star)
absent = [n for n in anygeometry.__all__ if n not in star or star[n] is not getattr(anygeometry, n)]
print(json.dumps(dict(early=early, missing=missing, wrong=wrong, modules=modules, unbound=unbound, changed=changed,
                      absent=absent)))
''')
    assert not any(facts.values()), facts


def test_a_pickle_opens_in_a_process_that_only_imported_the_package(tmp_path):
    path = tmp_path / 'names.pickle'
    path.write_bytes(pickle.dumps([getattr(anygeometry, name) for name in NAMES]))
    assert _run("import json, pickle, sys, anygeometry; row = pickle.load(open(sys.argv[1], 'rb')); "
                "print(json.dumps([v is getattr(anygeometry, n) for n, v in zip(sys.argv[2].split(), row)]))",
                str(path), ' '.join(NAMES)) == [True] * len(NAMES)


def test_loading_a_module_of_the_table_changes_nothing_that_was_loaded():
    """No module of the table registers anything in another one, so it does not matter when it is loaded."""
    facts = _run(r'''
import abc, copyreg, importlib, json, sys, types
import anygeometry
PYTHON = ('__annotations_cache__', '__annotate_func__', '__slotnames__')
def shape(value):
    if type(value) is dict:
        return tuple((id(k), id(v)) for k, v in value.items())
    if type(value) in (list, tuple):
        return tuple(map(id, value))
    if type(value) in (set, frozenset):
        return frozenset(map(id, value))
    if isinstance(value, type):
        row = [(k, id(v), shape(v) if type(v) in (dict, list, set) else None)
               for k, v in vars(value).items() if k not in PYTHON]
        return (*row, tuple(sorted(map(str, abc._get_dump(value)[0]))) if isinstance(value, abc.ABCMeta) else None)
def state():
    return {(name, key): (id(value), shape(value)) for name, module in list(sys.modules.items())
            if name.startswith('anygeometry') for key, value in list(vars(module).items())}
before, reducers = state(), dict(copyreg.dispatch_table)
kept = [dict(vars(m)) for m in list(sys.modules.values()) if type(m) is types.ModuleType]    # no identity is used again
for module, _ in anygeometry._FIRST_USE:
    importlib.import_module('anygeometry.' + module)
after = state()
print(json.dumps(dict(compared=len(before), reducers=reducers == copyreg.dispatch_table,
                      changed=[k for k, v in before.items() if after.get(k) != v])))
''')
    assert facts['compared'] > 5000 and facts['reducers'] and not facts['changed'], facts


def test_threads_that_ask_first_at_the_same_time_get_the_same_objects():
    facts = _run(r'''
import json, sys, threading
import anygeometry
names = [n for _, row in anygeometry._FIRST_USE for n in row]
count = 8
barrier, rows, errors = threading.Barrier(count), [None] * count, []
def ask(k):
    order = names[k * 7:] + names[:k * 7] if k % 2 else names          # half of them the same name, half another one
    barrier.wait()
    try:
        found = {n: getattr(anygeometry, n) for n in order}
        rows[k] = [id(found[n]) for n in names]
    except BaseException as error:
        errors.append(repr(error))
sys.setswitchinterval(1e-5)
threads = [threading.Thread(target=ask, args=(k,)) for k in range(count)]
[t.start() for t in threads]; [t.join(120) for t in threads]
print(json.dumps(dict(errors=errors, alive=any(t.is_alive() for t in threads), same=all(row == rows[0] for row in rows))))
''')
    assert facts == dict(errors=[], alive=False, same=True)


@pytest.mark.parametrize('kind, shown', [('ImportError', 'ImportError'), ('OSError', 'OSError'),
                                         ('AttributeError', 'ImportError')])
@pytest.mark.parametrize('use', ['anygeometry.SketchDefinition', 'anygeometry.sketch',
                                 'exec("from anygeometry import SketchDefinition")'])
def test_a_module_that_cannot_be_loaded_shows_the_real_error(kind, shown, use):
    facts = _run(r'''
import json, sys
import anygeometry
class Broken:
    def find_spec(self, name, path=None, target=None):
        if name == 'anygeometry.sketch':
            raise __builtins__.__dict__[sys.argv[1]]('the disk is gone')
sys.meta_path.insert(0, Broken())
seen = []
for _ in range(2):
    try:
        eval(sys.argv[2])
    except Exception as error:
        seen.append([type(error).__name__, str(error)])
sys.meta_path.pop(0)
print(json.dumps(dict(seen=seen, after=eval('anygeometry.SketchDefinition').__name__)))
''', kind, use)
    assert [row[0] for row in facts['seen']] == [shown, shown] and facts['after'] == 'SketchDefinition', facts
    assert all('the disk is gone' in row[1] for row in facts['seen']), facts


def test_an_unknown_name_is_an_attribute_error():
    assert not hasattr(anygeometry, 'no_such_name')
    with pytest.raises(AttributeError, match="module 'anygeometry' has no attribute 'no_such_name'"):
        anygeometry.no_such_name
    with pytest.raises(ImportError):
        exec('from anygeometry import no_such_name')


MODEL = r'''
import json, sys
from uuid import UUID
import anygeometry
from anygeometry import GeometryModel, IntersectionBatchPolicy, apply_intersections, plan_intersections, to_dict
from anygeometry.generators import cylinder
def use_all():
    for module, names in anygeometry._FIRST_USE:
        for name in (module, *names):
            getattr(anygeometry, name)
def build():
    model = GeometryModel(model_id=UUID(int=20261230))
    model.insert_model(cylinder(1., 6., origin=(-3., 0., 0.), axis=(1., 0., 0.), radial_direction=(0., 1., 0.),
                                circumferential_segments=4))
    model.add_plate(model.add_points(((-2.5, -2., .2), (2.5, -2., .2), (2.5, 2., .2), (-2.5, 2., .2))))
    return model
'''


def test_the_time_of_loading_changes_no_plan_and_no_applied_model():
    code = MODEL + r'''
when, asked = sys.argv[1], 0
def callback():
    global asked
    asked += 1
    if when == 'while planning' and asked == 5:
        use_all()
    return False
policy = IntersectionBatchPolicy(cancellation_check=callback)
if when == 'before':
    use_all()
model = build()
plan = plan_intersections(model, sorted(model.faces), policy=policy)
if when == 'before applying':
    use_all()
apply_intersections(model, plan, policy=policy)
print(json.dumps([asked >= 5, plan.content_checksum, to_dict(model)]))
'''
    never, *others = (_run(code, when) for when in ('never', 'before', 'while planning', 'before applying'))
    assert never[0] and all(other == never for other in others)


@numpy_profile_test
def test_the_census_of_a_planning_process_refuses_nothing_new():
    """The table must not be mutable module state, and loaded modules of the table must not hold any that is refused."""
    code = MODEL + r'''
from anygeometry._planning_ledger import loaded_geometry_ledger
def refused():
    rows = loaded_geometry_ledger(trusted_image=True).rows
    return [path for path, row in rows.items() if row['action'] == 'decline']
first = refused()
use_all()
print(json.dumps([first, refused()]))
'''
    assert _run(code) == [[], []]


@numpy_profile_test
def test_no_planning_process_can_reach_a_module_of_the_table():
    """A worker refuses an import during a task. The planner's record of the code that its processes can reach imports
    every module it finds: it loads none of these. Loading them afterwards changes neither the record nor its checks."""
    facts = _run(r'''
import importlib, json, sys
import anygeometry
from anygeometry._planning_manifest import LoadedManifest
manifest = LoadedManifest(include_host=True)
loaded = [m for m, _ in anygeometry._FIRST_USE if 'anygeometry.' + m in sys.modules]
for module, names in anygeometry._FIRST_USE:
    for name in (module, *names):
        getattr(anygeometry, name)
manifest.verify(full=True)
again = LoadedManifest(include_host=True)
print(json.dumps(dict(roles=sorted(manifest.roles), nodes=manifest.nodes, loaded=loaded,
                      same=manifest.wire == again.wire and manifest.nodes == again.nodes)))
''')
    assert facts['roles'] == ['constructor', 'host'] and facts['nodes'] > 10000 and facts['same'], facts
    assert not facts['loaded'], ('planning can reach these modules: import them at the top of '
                                 f"src/anygeometry/__init__.py instead ({facts['loaded']})")
