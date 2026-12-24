"""The two ways a two-worker tree can run out of memory without the stopped worker's own signed note.

Seen on real runs under the 512 MiB cap: a worker out of memory while it checks the sources again, when its note is
withdrawn on purpose; and Python calling a valid source file a syntax error when it runs out of memory compiling it.
Checksum-valid metadata fixtures only, not measured native resource evidence.
"""
import hashlib
import json

import pytest

import _planning_platform_contract as contract
from anygeometry import _planning_executor as executor
from anygeometry import _planning_session as session
from anygeometry._planning_qualification import QualificationDecline
from test_planning_memory_process import _controlled_terminal512

LIMIT = 4_000_000
ENDED = 'session child ended before reply'
SYNTAX = 'SyntaxError: invalid syntax (batch_intersections.py, line 85)'
PACKAGE = executor.Path(executor.__file__).resolve().parent
SOURCE = str(PACKAGE/'batch_intersections.py')


def _write(path, value, kind):
    path.unlink(missing_ok=True)
    packet = executor.pack(value, kind)
    executor.write_packet(path, packet)
    return packet['sha256']


def _trace(frames, *last):
    return '\n'.join(['Traceback (most recent call last):', *(f'  File "{PACKAGE/name}", line 1, in {function}'
                      for name, function in frames), *last, ''])


DURING_SOURCES = (('_planning_child.py', '<module>'), ('_planning_child.py', 'main'), ('_planning_session.py', 'session_worker'),
                  ('_planning_executor.py', 'verify_sources'), ('_planning_executor.py', 'source_files'))
DURING_COMPILE = (('_planning_child.py', '<module>'), ('_planning_child.py', 'main'), ('_planning_session.py', 'session_worker'),
                  ('_planning_ledger.py', 'package_worker_ledger'), ('_planning_manifest.py', 'source'))


class Stop:
    """A stopped tree: worker ``stopped`` ended without a signed note, the other one published its own. ``ended``: as at
    the check of the sources, else as at a compile. ``own`` and ``command``: changes of the stopped worker's setup and
    command that every later record is bound to."""

    def __init__(self, tmp_path, monkeypatch, reuse, stopped=1, *, ended=None, own=None, command=None):
        self.error, self.control, self.source, self.document, self.request = _controlled_terminal512(tmp_path, monkeypatch, reuse)
        self.reuse, self.folder = reuse, self.control.directory/('session' if reuse else 'pair')
        setup = executor.read_packet(self.folder/'session.json', 'session')
        setup['sources'] = executor.source_files()
        self.session = _write(self.folder/'session.json', setup, 'session')
        task = dict(kind='pair', cost=1.)
        self.command = _write(self.folder/'command-0.json', dict(session=self.session, sequence=0, previous=self.session,
                                                                 stage='pair', tasks=[task]), 'session-command')
        self.workers = []
        for index in range(2):
            worker = self.folder/f'worker-{index}'
            worker.mkdir()
            record = dict(session_sha256=self.session, worker=index, model=setup['model'], sources=setup['sources'], expected={},
                       workers=2, batch_size=None)
            if index == stopped: record.update(own or {})
            digest = _write(worker/'session.json', record, 'session-worker')
            body = dict(session=self.session, sequence=0, previous=digest, stage='pair', tasks=[], worker=index, parent_request=self.command)
            if index == stopped: body.update(command or {})
            request = _write(worker/'command-0.json', body, 'session-worker-command')
            bound = dict(session_sha256=self.session, worker=index, worker_setup_sha256=digest)
            self.workers.append((worker, bound, request))
        self.stopped, self.other = self.workers[stopped], self.workers[1-stopped]
        worker, bound, request = self.other
        _write(worker/'admitted-0.json', dict(stage='pair', sequence=0), 'admitted')
        self.signed = dict(bound, request_sha256=request, status='declined', reason='MemoryError: ', sequence=0,
                           memory_failure='armed-command-v1')
        _write(worker/'result.json', self.signed, 'worker-result')
        (worker/'stderr.txt').write_text('')
        worker, bound, _ = self.stopped
        self.prepared = dict(bound, status='declined', reason='MemoryError: ', memory_failure='armed-setup-v1')
        _write(worker/'memory-error.pending.json', self.prepared, 'worker-result')
        if reuse if ended is None else ended:
            (worker/'stderr.txt').write_text(_trace(DURING_SOURCES, 'MemoryError'))
            self.result(ENDED)
        else:
            _write(worker/'result.json', dict(bound, status='declined', reason=SYNTAX, process_seconds=1.), 'worker-result')
            (worker/'stderr.txt').write_text(_trace(DURING_COMPILE, f'  File "{SOURCE}", line 85', '    raise', 'SyntaxError: invalid syntax'))
            self.result(SYNTAX)

    def result(self, reason):
        reason = 'QualificationDecline: '+reason
        self.error.__cause__.__context__ = QualificationDecline(reason)
        _write(self.folder/'result.json', dict(status='declined', reason=reason, session_sha256=self.session,
                                               request_sha256=self.command), 'result')

    def check(self):
        contract.assert_unsupported512_terminal(self.error, reuse=self.reuse, control=self.control, source=self.source,
                                                document=self.document, calls=['candidate'], request=self.request)


@pytest.mark.parametrize('stopped', (0, 1))
@pytest.mark.parametrize('reuse', (True, False))
def test_a_proved_stop_is_named_in_the_summary(tmp_path, monkeypatch, reuse, stopped):
    stop = Stop(tmp_path, monkeypatch, reuse, stopped)
    stop.check()
    summary = json.loads((stop.control.directory/'unsupported512-terminal.json').read_text())
    assert [row['stop'] for row in summary['failures']] == ['out-of-memory-in-source-check' if reuse else 'out-of-memory-in-compile']
    assert summary['parallel_qualified'] is False and summary['memory_bound_accepted'] is False


def _rewrite(stop, which, name, kind, **changes):
    path = getattr(stop, which)[0]/name
    value = executor.read_packet(path, kind)
    for key, change in changes.items():
        if change is None: value.pop(key)
        else: value[key] = change
    _write(path, value, kind)


@pytest.mark.parametrize('reuse', (True, False))
def test_a_stop_is_named_only_in_the_lifecycle_it_was_seen_in(tmp_path, monkeypatch, reuse):
    with pytest.raises(AssertionError, match='unknown reason'):
        Stop(tmp_path, monkeypatch, reuse, ended=not reuse).check()


@pytest.mark.parametrize('changes', (dict(own=dict(session_sha256='d'*64)), dict(own=dict(worker=0)), dict(own=dict(sources={})),
                                     dict(own=dict(model={})), dict(command=dict(sequence=1)), dict(command=dict(parent_request='d'*64))),
                         ids=lambda changes: '-'.join(next(iter(changes.values()))))
def test_a_worker_of_another_tree_or_command_is_refused(tmp_path, monkeypatch, changes):
    with pytest.raises((AssertionError, QualificationDecline)):
        Stop(tmp_path, monkeypatch, True, **changes).check()


def test_a_syntax_error_in_a_source_that_is_not_valid_is_refused(tmp_path, monkeypatch):
    """Captured, unchanged and bound as a real run's, so only compiling it here tells."""
    broken, own = tmp_path/'package'/'batch_intersections.py', PACKAGE/'_planning_session.py'
    broken.parent.mkdir()
    sources = {}
    monkeypatch.setattr(executor, 'source_files', lambda: dict(sources))
    for text, valid in ((b'x = 1\n', True), (b'def broken(:\n', False)):
        broken.write_bytes(text)
        sources.update({str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (broken, own)})
        base = tmp_path/str(valid)
        base.mkdir()
        stop = Stop(base, monkeypatch, False)
        if valid:
            stop.check()
        else:
            with pytest.raises(AssertionError, match='not valid Python'):
                stop.check()


COMMON = ('no breach', 'left running', 'no signed note', 'other session', 'other worker', 'other command', 'unsigned reason', 'other status',
          'other error', 'unread cause', 'sources changed', 'wrong lifecycle')


@pytest.mark.parametrize('stopped', (0, 1))
@pytest.mark.parametrize('fault', (*COMMON, 'no prepared note', 'prepared for another setup', 'withheld result', 'admitted',
                                   'no command', 'other place', 'other last error', 'no log'))
def test_an_unproved_end_before_the_reply_is_refused(tmp_path, monkeypatch, fault, stopped):
    stop = Stop(tmp_path, monkeypatch, True, stopped)
    worker = stop.stopped[0]
    if fault == 'no prepared note': (worker/'memory-error.pending.json').unlink()
    elif fault == 'prepared for another setup': _rewrite(stop, 'stopped', 'memory-error.pending.json', 'worker-result', worker_setup_sha256='d'*64)
    elif fault == 'withheld result': _write(worker/'result.json', dict(stop.stopped[1], status='declined', reason='ValueError: x'), 'worker-result')
    elif fault == 'admitted': _write(worker/'admitted-0.json', dict(stage='pair', sequence=0), 'admitted')
    elif fault == 'no command': (worker/'command-0.json').unlink()
    elif fault == 'other place': (worker/'stderr.txt').write_text(_trace(DURING_SOURCES[:3], 'MemoryError'))
    elif fault == 'other last error': (worker/'stderr.txt').write_text(_trace(DURING_SOURCES, 'OSError: MemoryError'))
    elif fault == 'no log': (worker/'stderr.txt').write_text('')
    else: _common(stop, monkeypatch, fault, SYNTAX)
    with pytest.raises((AssertionError, QualificationDecline, executor.PlannerSourceChanged, FileNotFoundError)):
        stop.check()


@pytest.mark.parametrize('stopped', (0, 1))
@pytest.mark.parametrize('fault', (*COMMON, 'other file', 'other line', 'not compiling', 'other last error', 'result of another setup'))
def test_an_unproved_syntax_error_is_refused(tmp_path, monkeypatch, fault, stopped):
    stop = Stop(tmp_path, monkeypatch, False, stopped)
    worker = stop.stopped[0]
    log, compiling = worker/'stderr.txt', (f'  File "{SOURCE}", line 85', '    raise', 'SyntaxError: invalid syntax')
    if fault == 'other file': _rewrite(stop, 'stopped', 'result.json', 'worker-result', reason='SyntaxError: invalid syntax (missing.py, line 85)')
    elif fault == 'other line': log.write_text(_trace(DURING_COMPILE, compiling[0].replace('85', '86'), *compiling[1:]))
    elif fault == 'not compiling': log.write_text(_trace(DURING_COMPILE[:-1], *compiling))
    elif fault == 'other last error': log.write_text(_trace(DURING_COMPILE, *compiling, 'ValueError: later'))
    elif fault == 'result of another setup': _rewrite(stop, 'stopped', 'result.json', 'worker-result', worker_setup_sha256='d'*64)
    else: _common(stop, monkeypatch, fault, ENDED)
    with pytest.raises((AssertionError, QualificationDecline, executor.PlannerSourceChanged, FileNotFoundError)):
        stop.check()


@pytest.mark.parametrize('fault', ('valid', 'broken', 'changed', 'twice'))
def test_only_an_unchanged_source_that_compiles_disproves_a_syntax_error(tmp_path, fault):
    path = tmp_path/'module.py'
    path.write_bytes(b'def broken(:\n' if fault == 'broken' else b'x = 1\n')
    sources = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
    if fault == 'changed': path.write_bytes(b'x = 2\n')
    elif fault == 'twice': sources[str(tmp_path/'other'/'module.py')] = 'd'*64
    if fault == 'valid':
        contract._compiles_here(sources, 'module.py')
    else:
        with pytest.raises(AssertionError):
            contract._compiles_here(sources, 'module.py')


def _common(stop, monkeypatch, fault, other_reason):
    if fault in ('no breach', 'left running'):
        path = stop.folder/'cleanup.json'
        cleanup = json.loads(path.read_text())
        if fault == 'no breach': cleanup['memory_observation']['peak_job_bytes'] = 512*1024**2
        else: cleanup['active_processes'] = 1
        path.write_text(json.dumps(cleanup))
    elif fault == 'no signed note': (stop.other[0]/'result.json').unlink()
    elif fault == 'other session': _rewrite(stop, 'other', 'result.json', 'worker-result', session_sha256='d'*64)
    elif fault == 'other worker': _rewrite(stop, 'other', 'result.json', 'worker-result', worker=stop.stopped[1]['worker'])
    elif fault == 'other command': _rewrite(stop, 'other', 'result.json', 'worker-result', request_sha256='d'*64)
    elif fault == 'unsigned reason': _rewrite(stop, 'other', 'result.json', 'worker-result', memory_failure=None)
    elif fault == 'other status': _rewrite(stop, 'other', 'result.json', 'worker-result', status='passed')
    elif fault == 'other error': stop.error.__cause__.__context__.__context__ = RuntimeError('unrelated')
    elif fault == 'unread cause': stop.error.__cause__.__context__ = QualificationDecline('QualificationDecline: '+other_reason)
    elif fault == 'sources changed': monkeypatch.setattr(executor, 'source_files', lambda: {SOURCE: 'd'*64})
    elif fault == 'wrong lifecycle': stop.result(other_reason)
    else: raise ValueError(fault)
