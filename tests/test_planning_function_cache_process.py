"""The exact function cache stays small in the real planner and worker children.

``package_worker_ledger`` walks the reset stores that have no budget of their own against a shared
80,000-identity bound, so a large
``exact_predicates._FUNCTION_CACHE`` declines parallel planning (about 3,000 cached ``sincos`` series still
pass, 5,000 do not; about 21 identities per ``sincos`` and 15 per ``atan`` entry). This is an accepted limit
(owner, 2026-12-02): the ledger is built only in the planner and worker children. There the planning manifest
adds ``__slotnames__`` to ``Box``/``Canonical`` and the reuse gate then refuses, so nothing more is stored.
This test checks that for the fixture model: the cache size when each child's ledger is built, before every
reset (the only thing that removes entries below the size limit) and when the child ends, and the gate at the
build and the end. It does not bound what a child stores before its ledger exists for other models.

The children check their own sources, so the probes go into a private copy of the package and the whole
preparation runs from that copy.
"""
from _planning_numpy_profile_contract import numpy_profile_test
from _planning_platform_contract import windows_owned_test
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import anygeometry

#: Far below the declining size; the children's own start-up work is what may be in the cache.
_SMALL = 256

_PROBE = '''

def _reuse_probe(folder, name):
    from anygeometry import exact_predicates as ep
    (folder / ('reuse-probe-' + name + '.json')).write_text(json.dumps(
        [len(ep._FUNCTION_CACHE), ep._function_key(ep.Canonical(2)) is not None,
         __import__('os').getpid()]), encoding='utf-8')
'''

#: Run before every reset of the package ledger: append the size the reset is about to discard.
_RESET_PROBE = ("with open(__file__ + '.reset-probe-' + str(__import__('os').getpid()), 'a') as probe:"
                " probe.write(str(len(__import__('anygeometry.exact_predicates').exact_predicates._FUNCTION_CACHE))"
                " + chr(10))")

_DRIVER = r'''
import os, sys
from pathlib import Path
from anygeometry import batch_intersections as bi
from anygeometry._planning_canaries import _fixture
from anygeometry._planning_host import StageControl
from anygeometry.serialization import from_dict, to_dict

if __name__ == '__main__':
    document = to_dict(_fixture()[0])
    os.environ['ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING'] = '0'
    reference = from_dict(document)
    serial = bi.plan_intersections(reference, tuple(reference.faces), policy='connect')
    bi.apply_intersections(reference, serial, policy='connect')
    expected = (serial.content_checksum, to_dict(reference)['checksum']['value'])

    def observed(plan):
        target = from_dict(document)
        bi.apply_intersections(target, plan, policy='connect')
        return plan.content_checksum, to_dict(target)['checksum']['value']

    # reuse_workers=False through the public call selects the package stages: the children build the package ledger.
    control = StageControl(Path(sys.argv[1]), expected_ci=expected, observed_ci=observed, workers=2,
                           reuse_workers=False, timeout=100)
    os.environ['ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING'] = '1'
    source = from_dict(document)
    bi.plan_intersections(source, tuple(source.faces), policy='connect', _parallel_control=control)
    assert control.mode == 'parallel', control.decline_reason
    print('directory', control.directory)
'''


def _insert_after(path, start, line):
    """Add ``line`` after the one line starting (indented) with ``start``, at the same indentation."""
    rows = path.read_text(encoding='utf-8').split('\n')
    found = [index for index, row in enumerate(rows) if row.strip().startswith(start)]
    assert len(found) == 1, (path.name, start, found)
    row = rows[found[0]]
    rows.insert(found[0] + 1, row[:len(row) - len(row.lstrip())] + line)
    path.write_text('\n'.join(rows), encoding='utf-8')


@windows_owned_test
@numpy_profile_test
def test_function_cache_is_small_and_closed_in_planner_and_worker_children(tmp_path):
    package = tmp_path / 'copy' / 'anygeometry'
    shutil.copytree(Path(anygeometry.__file__).parent, package, ignore=shutil.ignore_patterns('__pycache__'))
    session = package / '_planning_session.py'
    _insert_after(session, "ledger=ledger_api.package_worker_ledger(model,", "_reuse_probe(folder,'built-planner')")
    _insert_after(session, "stamp=time.perf_counter();ledger=ledger_api.package_worker_ledger(context.model,",
                  "_reuse_probe(folder,'built-worker')")
    session.write_text(session.read_text(encoding='utf-8') + _PROBE, encoding='utf-8')
    _insert_after(package / '_planning_child.py', "result['process_seconds'] = time.perf_counter()-started",
                  "if role.startswith('session-'):"
                  " __import__('anygeometry._planning_session')._planning_session._reuse_probe(folder,'end-'+role[8:])")
    ledger = package / '_planning_ledger.py'
    rows = ledger.read_text(encoding='utf-8').split('\n')
    found = [index for index, row in enumerate(rows) if row.strip() == 'def reset_for_batch(self,*,owned_worker):']
    assert len(found) == 1, found
    rows.insert(found[0] + 1, '        ' + _RESET_PROBE)
    ledger.write_text('\n'.join(rows), encoding='utf-8')
    driver = tmp_path / 'driver.py'
    driver.write_text(_DRIVER, encoding='utf-8')
    environment = dict(os.environ, PYTHONPATH=str(package.parent), PYTHONDONTWRITEBYTECODE='1',
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    environment.pop('PYTHONOPTIMIZE', None)
    run = subprocess.run([sys.executable, str(driver), str(tmp_path / 'run')], env=environment,
                         capture_output=True, text=True, timeout=240)
    assert run.returncode == 0, run.stderr[-4000:]
    directory = Path(run.stdout.split('directory ', 1)[1].strip())
    seen = {}
    for path in directory.rglob('reuse-probe-*.json'):
        seen.setdefault(path.stem[len('reuse-probe-'):], []).append(json.loads(path.read_text(encoding='utf-8')))
    print(seen)
    counts = {name: len(rows) for name, rows in seen.items()}
    # One session per stage (pair, face), each with its planner and two workers.
    assert counts == {'built-planner': 2, 'end-planner': 2, 'built-worker': 4, 'end-worker': 4}, counts
    resets = {path.name.rsplit('-', 1)[1]: [int(line) for line in path.read_text().split()]
              for path in package.glob('_planning_ledger.py.reset-probe-*')}
    print(resets)
    workers = {pid for _entries, _admitted, pid in seen['built-worker']}
    assert len(workers) == 4 and workers <= {int(pid) for pid in resets}, (workers, resets)  # each worker reset
    assert all(entries <= _SMALL for sizes in resets.values() for entries in sizes), resets
    for name, rows in seen.items():
        for entries, reuse_admitted, _pid in rows:
            assert entries <= _SMALL, (name, seen)
            assert not reuse_admitted, (name, seen)
