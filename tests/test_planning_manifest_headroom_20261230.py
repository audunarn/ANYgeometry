"""The record of the code that a planning process can reach stays clear of its bound (2026-12-30).

The normal worker route records every object that the planner and its workers can reach (``LoadedManifest``) and declines
when there are more than 120,000. Planning is then still correct, but it runs without worker processes, and only the
record of the run says so. Main e4300703 needs 98,780 for this plate model (98,615 without a model).
The record also holds the model's reverse incidence, so it grows with the model: 27 for each member with one axis edge.
The owner raised the bound from 100,000 to 120,000 on 2026-12-30 (decision 333). This test fails from 108,000 (90 %),
while there is still time to act.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

from _planning_numpy_profile_contract import numpy_profile_test

from anygeometry import _planning_manifest

SOURCE = pathlib.Path(_planning_manifest.__file__).resolve()
BOUND, WARNING = 120000, 108000
PROBE = r'''
import json
from anygeometry import GeometryModel
from anygeometry._planning_executor import freeze_model, thaw_model
from anygeometry._planning_manifest import LoadedManifest
model = GeometryModel()
model.add_plate(model.add_points(((0., 0., 0.), (4., 0., 0.), (4., 3., 0.), (0., 3., 0.))))
manifest = LoadedManifest(thaw_model(freeze_model(model)), include_host=True)      # as for a real plan
parts = {'common': manifest.callables, **manifest.roles}
print(json.dumps(dict(nodes=manifest.nodes, edges=max(part.graph['assembled_edges'] for part in parts.values()),
                      parts={name: part.nodes for name, part in parts.items()})))
'''


def test_the_linked_bounds_are_the_owner_value():
    # References, passive metadata, objects of the record, all roles together, and all roles together at each check. The
    # numbers stay in the code: the record holds the code, and a module variable could be changed.
    text = SOURCE.read_text(encoding='utf-8')
    assert re.findall(r'>=?(\d{5,})', text) == [str(BOUND)]*5
    assert set(re.findall(r'\b\d{5,}\b', ' '.join(re.findall(r'[^\n]*bound[^\n]*', text)))) == {str(BOUND)}


@numpy_profile_test
def test_the_record_of_the_reachable_code_leaves_a_tenth_of_its_bound_free():
    result = subprocess.run([sys.executable, '-c', PROBE], capture_output=True, text=True, timeout=600,
                            env=dict(os.environ, PYTHONPATH=str(SOURCE.parents[1])))
    assert result.returncode == 0, result.stderr[-2000:]
    facts = json.loads(result.stdout.strip().splitlines()[-1])
    used = max(facts['nodes'], facts['edges'])
    assert used < WARNING, (
        f'{used:,} of {BOUND:,} are used: {facts}. Take code out of the reach of the planner, make the record smaller, or '
        'ask the owner for a higher bound. Do not change WARNING.')
