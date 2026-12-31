"""The planner's record of what its processes can reach stays clear of its bound (2026-12-30).

The normal worker route records the code that the planner and its workers can reach, and the model's reverse incidence
(``LoadedManifest``). When the record does not fit in its bounds, the route declines: the plan is the same, but it is made
without worker processes, and only the record of the run says so. The code needs about 98,600 of 120,000. The model's incidence
has a bound of its own, also 120,000 (2026-12-31). Before, it was counted with the code: 27 for each straight member of
one axis edge, so that a plate with 46 such members was refused on main e4300703.
The owner raised the bound from 100,000 to 120,000 on 2026-12-30 (decision 333). This test fails from 108,000 (90 %),
while there is still time to act.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest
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
model.add_plate(model.add_points(((0., 0., 0.), (201., 0., 0.), (201., 3., 0.), (0., 3., 0.))))
for i in range(200):
    model.add_member([model.add_line(*model.add_points(((i + .5, 1., 0.), (i + .5, 2., 0.))))])
manifest = LoadedManifest(thaw_model(freeze_model(model)), include_host=True)
parts = {'common': manifest.callables, **manifest.roles}
print(json.dumps(dict(nodes=manifest.nodes, edges=max(part.graph['assembled_edges'] for part in parts.values()),
                      parts={name: part.nodes for name, part in parts.items()},
                      without_model=LoadedManifest(include_host=True).nodes,
                      model=sum(part.authority_nodes for part in parts.values()))))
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
    # 200 members: counted for themselves, and not with the code (which would then be 5,568 more).
    assert facts['nodes'] == facts['without_model'] and 5400 < facts['model'] < 6000, facts
    used = max(facts['nodes'], facts['edges'])
    assert used < WARNING, (
        f'{used:,} of {BOUND:,} are used: {facts}. Take code out of the reach of the planner, make the record smaller, or '
        'ask the owner for a higher bound. Do not change WARNING.')


@numpy_profile_test
def test_a_model_past_its_own_bound_over_all_roles_is_declined():
    from anygeometry import GeometryModel, serialization
    from anygeometry._planning_qualification import QualificationDecline
    model = GeometryModel()
    serialization._qualified_documents[model] = ('checksum', tuple(range(42000)), (True,))
    with pytest.raises(QualificationDecline, match=f'authority metadata bound {BOUND} exceeded') as caught:
        _planning_manifest.LoadedManifest(model, include_host=True)
    assert set(caught.value.completed_roles) == {'common', 'constructor'}      # 42,000 there and 84,000 in host
