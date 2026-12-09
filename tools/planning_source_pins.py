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

--repin rewrites only the named modules' digests, in the common table and in
every role table that pins them, keeping the manifest's bytes otherwise intact.
"""

import argparse
import ast
import hashlib
from pathlib import Path
import re
import sys

MANIFEST = Path(__file__).resolve().parents[1] / 'src' / 'anygeometry' / '_planning_manifest.py'
TABLES = ('_MODEL_CALLER_SOURCE_PINS', '_ROLE_MODEL_CALLER_SOURCE_PINS')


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
    rows = list(_rows(tables))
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
            if module not in args.repin or (name == TABLES[0]) != (role == 'common'):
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
    MANIFEST.write_bytes(raw)
    remaining = [(r, m) for r, m, p in _rows(_tables(raw)) if current[m] != p]
    print(f'{len(remaining)} pins still drifted' + (': ' + ', '.join(f'{r}:{m}' for r, m in remaining)
                                                    if remaining else ''))
    return 1 if remaining else 0


if __name__ == '__main__':
    sys.exit(main())
