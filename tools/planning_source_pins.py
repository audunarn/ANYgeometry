"""Check or re-pin the planner's model-caller source pins.

verify_operation_registry() in src/anygeometry/_planning_manifest.py declines
qualified planning when a pinned module's source bytes differ from its pin
(``operation caller source outside fixed registry: <module>``). A pin is a
review gate, not a cache key: re-pin a module only after reviewing its source
change for new direct or dynamic GeometryModel calls that _MODEL_CALLER_EDGES
(or the role edges) do not declare.

    py -3.14 tools/planning_source_pins.py            # check, exit 1 on drift
    py -3.14 tools/planning_source_pins.py --repin anygeometry.material_arrangement

Digests are of the files under this checkout's src/, whatever PYTHONPATH says.

--repin rewrites only the named modules' digests, in the common table, in
every role table that pins them and in the inline guard digests (GUARDS),
keeping the manifest's bytes otherwise intact.
"""

import argparse
import ast
import hashlib
from pathlib import Path
import re
import sys

MANIFEST = Path(__file__).resolve().parents[1] / 'src' / 'anygeometry' / '_planning_manifest.py'
TABLES = ('_MODEL_CALLER_SOURCE_PINS', '_ROLE_MODEL_CALLER_SOURCE_PINS')
# Whole-file digests written inline in the manifest (role 'guard'), found from the
# manifest's syntax tree, never by text patterns:
# 1. "if data[0] != <hex>:" whose body raises one of the refusals below;
# 2. every row of the R4 context loop in _bind_inactive_r4_context, whose first
#    element is resolved through that function's own "from . import" bindings;
# 3. every row of the dormant-entry table "registered" in _bind_dormant_r4_entry.
# A row of 2 or 3 that does not have the expected shape is an error.
GUARDS = {'anygeometry.interior_edges': 'serial interior document guard source changed',
          'anygeometry.r3_source_stations': 'unqualified R3 source-station reader source'}
_HEX = re.compile(r'[0-9a-f]{64}')


def _span(lines, node):
    """Byte span of a one-line string constant's digest (inside its quotes)."""
    if node.lineno != node.end_lineno:
        raise SystemExit(f'pin literal spans lines at {node.lineno}')
    start = sum(len(line) for line in lines[:node.lineno - 1]) + node.col_offset + 1
    return start, start + 64


def _digest_node(node, where):
    if type(node) is not ast.Constant or type(node.value) is not str or not _HEX.fullmatch(node.value):
        raise SystemExit('unparsed pin row: ' + where)
    return node


def _function(tree, name):
    found = [node for node in tree.body if type(node) is ast.FunctionDef and node.name == name]
    if len(found) != 1:
        raise SystemExit('manifest function not found exactly once: ' + name)
    return found[0]


def _guards(raw):
    """[(module, span, digest)] for every inline whole-file pin."""
    tree = ast.parse(raw)
    lines = raw.splitlines(keepends=True)
    found = []
    for module, refusal in GUARDS.items():
        hits = []
        for node in ast.walk(tree):
            if (type(node) is ast.If and type(node.test) is ast.Compare and len(node.test.comparators) == 1
                    and type(node.test.ops[0]) is ast.NotEq and len(node.body) == 1
                    and type(node.body[0]) is ast.Raise and refusal in ast.unparse(node.body[0])):
                hits.append(_digest_node(node.test.comparators[0], module))
        if len(hits) != 1:
            raise SystemExit('guard pin not found exactly once: ' + module)
        found.append((module, _span(lines, hits[0]), hits[0].value))
    context = _function(tree, '_bind_inactive_r4_context')
    imported = {alias.asname or alias.name: 'anygeometry.' + alias.name
                for node in ast.walk(context) if type(node) is ast.ImportFrom
                and node.level == 1 and node.module is None for alias in node.names}
    loops = [node for node in ast.walk(context) if type(node) is ast.For and type(node.iter) is ast.Tuple]
    if len(loops) != 1:
        raise SystemExit('R4 context row loop not found exactly once')
    for row in loops[0].iter.elts:
        where = 'R4 context row ' + ast.unparse(row)[:60]
        if type(row) is not ast.Tuple or len(row.elts) != 5 or type(row.elts[0]) is not ast.Name:
            raise SystemExit('unparsed pin row: ' + where)
        if row.elts[0].id not in imported:
            raise SystemExit('R4 context row module is not a relative import: ' + where)
        node = _digest_node(row.elts[4], where)
        found.append((imported[row.elts[0].id], _span(lines, node), node.value))
    entry = _function(tree, '_bind_dormant_r4_entry')
    tables = [node.value for node in entry.body if type(node) is ast.Assign
              and [getattr(t, 'id', None) for t in node.targets] == ['registered']]
    if len(tables) != 1 or type(tables[0]) is not ast.Dict:
        raise SystemExit('dormant R4 entry table not found exactly once')
    for key, value in zip(tables[0].keys, tables[0].values):
        where = 'dormant R4 entry ' + ast.unparse(key)[:60] if key is not None else 'dormant R4 entry **'
        if (type(key) is not ast.Constant or type(key.value) is not str or not key.value.startswith('anygeometry.')
                or type(value) is not ast.Tuple or len(value.elts) != 2):
            raise SystemExit('unparsed pin row: ' + where)
        node = _digest_node(value.elts[0], where)
        found.append((key.value, _span(lines, node), node.value))
    for _, (start, end), digest in found:
        if raw[start:end].decode() != digest:
            raise SystemExit('pin literal offset mismatch: ' + digest[:16])
    return found


def _tables(raw):
    found = {}
    for name in TABLES:
        match = re.search(rb'^' + name.encode() + rb' = (.*?)\r?$', raw, re.M)
        if match is None:
            raise SystemExit('pin table not found: ' + name)
        found[name] = (match.span(1), ast.literal_eval(match.group(1).decode()))
    return found


def _rows(tables):
    common = tables['_MODEL_CALLER_SOURCE_PINS'][1]
    yield from (('common', module, digest) for module, digest in common.items())
    for role, pins in tables['_ROLE_MODEL_CALLER_SOURCE_PINS'][1].items():
        yield from ((role, module, digest) for module, digest in pins.items())


def _all_rows(raw):
    yield from _rows(_tables(raw))
    yield from (('guard', module, digest) for module, _, digest in _guards(raw))


def _source(module):
    """The pinned module's file in THIS checkout (src/), never whichever copy is importable."""
    parts = module.split('.')
    base = MANIFEST.parents[1].joinpath(*parts)
    path = base / '__init__.py' if base.is_dir() else base.with_suffix('.py')
    if not path.is_file():
        raise SystemExit('pinned module has no source in this checkout: ' + module)
    loaded = sys.modules.get(module)
    if loaded is not None and Path(loaded.__file__).resolve() != path.resolve():
        raise SystemExit(f'{module} is imported from {loaded.__file__}, not this checkout')
    return path


def _digest(module):
    return hashlib.sha256(_source(module).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repin', action='append', default=[], metavar='MODULE',
                        help='reviewed module whose pins are set to its current source digest')
    args = parser.parse_args(argv)
    raw = MANIFEST.read_bytes()
    tables = _tables(raw)
    rows = list(_all_rows(raw))
    known = {module for _, module, _ in rows}
    unknown = sorted(set(args.repin) - known)
    if unknown:
        raise SystemExit('not a pinned module: ' + ', '.join(unknown))
    current = {module: _digest(module) for module in sorted(known)}
    drift = [(role, module, pinned) for role, module, pinned in rows if current[module] != pinned]
    for role, module, pinned in drift:
        print(f'{role:12s} {module}: pinned {pinned[:16]} current {current[module][:16]}'
              + ('  -> re-pinned' if module in args.repin else ''))
    if not args.repin:
        print(f'{len(rows)} pins, {len(drift)} drifted')
        return 1 if drift else 0
    # Rewrite each table's text by exact "'module': 'old'" substitution (unique per table).
    for name in reversed(TABLES):  # later span first keeps earlier offsets valid
        (start, end), _ = tables[name]
        text = raw[start:end]
        for role, module, pinned in drift:
            if module not in args.repin or role == 'guard' or (name == TABLES[0]) != (role == 'common'):
                continue
            old = f"'{module}': '{pinned}'".encode()
            new = f"'{module}': '{current[module]}'".encode()
            if role != 'common':
                head = f"'{role}': {{".encode()
                at = text.index(head)
                close = text.index(b'}', at)
                segment = text[at:close]
                if segment.count(old) != 1:
                    raise SystemExit(f'ambiguous pin text: {role} {module}')
                text = text[:at] + segment.replace(old, new) + text[close:]
            else:
                if text.count(old) != 1:
                    raise SystemExit(f'ambiguous pin text: {module}')
                text = text.replace(old, new)
        raw = raw[:start] + text + raw[end:]
    for module, (start, end), pinned in _guards(raw):
        if module in args.repin and pinned != current[module]:
            raw = raw[:start] + current[module].encode() + raw[end:]  # same length: spans stay valid
    MANIFEST.write_bytes(raw)
    remaining = [(r, m) for r, m, p in _all_rows(raw) if current[m] != p]
    print(f'{len(remaining)} pins still drifted' + (': ' + ', '.join(f'{r}:{m}' for r, m in remaining)
                                                    if remaining else ''))
    return 1 if remaining else 0


if __name__ == '__main__':
    sys.exit(main())
