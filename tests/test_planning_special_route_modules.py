"""Modules that only section and intersection curves need stay out of planning processes and do not stop the parallel
planner (2026-12-27).

``branch_predicates`` got two ``typing.NamedTuple`` classes. Such a class keeps its annotations in a dictionary (on Python 3.14 in a
cell of ``__annotate_func__``) that the planner's ledger refuses. So every plan ran serially, without an error, once the module
was loaded in a worker. The answers were the same, only slower. The classes are plain tuple classes now, as
``exact_curves._DoubleNode`` is.
"""
import copy
from fractions import Fraction
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import pytest

import anygeometry
from _planning_numpy_profile_contract import numpy_profile_test
from _planning_platform_contract import windows_owned_test

SPECIAL = ('branch_predicates', 'intersection_chart', 'nurbs_curve_faces', 'nurbs_section_faces')
# These hold classes that the ledger refuses, which does no harm as long as no planning process loads the module.
REFUSED = {'marine_prism': ('WetPrism',), 'survey_crossings': ('_Arc', '_ExactPlane')}
LOAD_ALL = '''
import importlib, pkgutil, sys
import anygeometry
for module in pkgutil.walk_packages(anygeometry.__path__, 'anygeometry.'):
    if not module.name.endswith('__main__'):
        importlib.import_module(module.name)
'''
SMALL_PLAN = '''
import json, sys
import anygeometry
def loaded(): return [name for name in sys.argv[1].split() if 'anygeometry.' + name in sys.modules]
at_import = loaded()
from anygeometry import GeometryModel, plan_intersections
from anygeometry.batch_intersections import IntersectionBatchPolicy
model = GeometryModel()
for corners in (((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)), ((1, 0, -1), (1, 2, -1), (1, 2, 1), (1, 0, 1))):
    model.add_plate(model.add_points(corners))
plan = plan_intersections(model, sorted(model.faces), policy=IntersectionBatchPolicy())
print(json.dumps([at_import, loaded(), len(plan.operands)]))
'''
REFUSED_CLASSES = LOAD_ALL + '''
import json, re
from anygeometry._planning_ledger import content_digest
from anygeometry._planning_purity import inventory
from anygeometry._planning_qualification import QualificationDecline
modules = tuple(module for name, module in sorted(sys.modules.items()) if (name + '.').startswith('anygeometry.'))
NUMPY_CLASSES = 'anygeometry._planning_runtime_anchor.ANCHOR['
stores, definitions = {}, {}
report = inventory(modules, max_nodes=10**8, max_depth=10**6, store_objects=stores, definition_objects=definitions)
def refused(store):                                  # as the ledger decides on what a class declares
    try:
        return id(store) not in definitions or not content_digest(store)
    except QualificationDecline:
        return True
classes = set()
for path, store in stores.items():
    match = re.fullmatch(r'(.+?)\\.(__annotations__|__annotations_cache__|__annotate_func__)(\\.cell\\[\\d+\\])*', path)
    owner = match[1] if match else ''
    if match and not owner.endswith('.__dict__') and not owner.startswith(NUMPY_CLASSES) and refused(store):
        classes.add(owner.removeprefix('anygeometry.'))
print(json.dumps([report.truncated, sorted(classes)]))
'''
WORKER_LEDGER = '''
import importlib, json, sys
for name in sys.argv[1].split():
    importlib.import_module('anygeometry.' + name)
from anygeometry._planning_ledger import loaded_geometry_ledger
ledger = loaded_geometry_ledger(trusted_image=True)
refused = [path for path, row in ledger.rows.items() if row['action'] == 'decline']
if not refused:
    ledger.prepare(owned_worker=True)
print(json.dumps(refused))
'''
PARALLEL_PLAN = LOAD_ALL + '''
import json, os, pathlib
from anygeometry import batch_intersections as batch, _planning_host as host
from anygeometry._planning_canaries import _fixture
from anygeometry.serialization import from_dict, to_dict
document = to_dict(_fixture()[0])
def applied(plan):
    model = from_dict(document)
    batch.apply_intersections(model, plan, policy='connect')
    return plan.content_checksum, to_dict(model)['checksum']['value']
def plan(**control):
    model = from_dict(document)
    return batch.plan_intersections(model, tuple(model.faces), policy='connect', **control)
os.environ['ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING'] = '0'
expected = applied(plan())
os.environ['ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING'] = '1'
control = host.StageControl(pathlib.Path(sys.argv[1]), expected_ci=expected, observed_ci=applied, workers=2,
                            reuse_workers=True)
result = plan(_parallel_control=control)
print(json.dumps([control.mode, control.decline_reason, control.ci_verified, applied(result) == expected]))
'''


def fresh(script, *arguments):
    environment = {key: value for key, value in os.environ.items() if key != 'PYTHONOPTIMIZE'}
    environment['PYTHONPATH'] = str(Path(anygeometry.__file__).resolve().parents[1])
    done = subprocess.run([sys.executable, '-c', script, *map(str, arguments)], capture_output=True, text=True,
                          env=environment, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_worker_is_admitted_with_the_special_modules_loaded():
    # the census and the reset that a worker makes before its first task (``_planning_child``)
    assert fresh(WORKER_LEDGER, ' '.join(SPECIAL)) == []


@windows_owned_test
@numpy_profile_test
def test_the_parallel_planner_runs_with_every_module_loaded_in_the_calling_process(tmp_path):
    assert fresh(PARALLEL_PLAN, tmp_path/'parallel') == ['parallel', None, True, True]


def test_no_class_adds_annotations_that_the_ledger_refuses():
    # the ledger knows _BranchConstants by name and owner (_TRUSTED_IMAGE_STORES)
    truncated, classes = fresh(REFUSED_CLASSES)
    known = {f'{module}.{name}' for module, names in REFUSED.items() for name in names}
    assert not truncated and set(classes) <= known | {'exact_curves._BranchConstants'}


def test_an_ordinary_plan_does_not_load_what_only_special_routes_need():
    assert fresh(SMALL_PLAN, ' '.join((*SPECIAL, *REFUSED))) == [[], [], 2]


def test_the_ends_of_a_section_curve_behave_as_the_tuples_they_were():
    from anygeometry.branch_predicates import BoundaryEnd, _Limit
    end, limit = BoundaryEnd(1, tuple), _Limit(None, Fraction(1, 3), -1, None, Fraction(1, 2), 0)
    assert (end.side, end.corners) == tuple(end) == (1, tuple) and end == BoundaryEnd(1, tuple) != BoundaryEnd(0, tuple)
    assert type(end.on_side(-1)) is BoundaryEnd and end.on_side(-1) == (-1, tuple) and end.side == 1
    assert (limit.view, limit.s, limit.sign, limit.root, limit.out, limit.at) == tuple(limit)
    assert limit.side == -1 and _Limit(None, limit.s, -1, None, limit.out, 1).side == 1
    assert repr(end) == "BoundaryEnd(side=1, corners=<class 'tuple'>)"
    assert repr(limit) == '_Limit(view=None, s=Fraction(1, 3), sign=-1, root=None, out=Fraction(1, 2), at=0)'
    for value in (end, limit):
        for clone in (copy.copy(value), copy.deepcopy(value), pickle.loads(pickle.dumps(value))):
            assert type(clone) is type(value) and clone == value and hash(clone) == hash(value)
        with pytest.raises(AttributeError):
            value.other = 1
        with pytest.raises(AttributeError):
            setattr(value, value._fields[0], 1)
