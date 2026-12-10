"""Check or re-pin the source SHA-256 pins held under src/.

The planner (src/anygeometry/_planning_manifest.py) declines qualified planning,
and nurbs_surface_intersection refuses to run, when a pinned source file differs
from its pin. A pin is a review gate, not a cache key: re-pin a module only
after reviewing its source change (for the planner: new direct or dynamic
GeometryModel calls that _MODEL_CALLER_EDGES or the role edges do not declare).

    py -3.14 tools/planning_source_pins.py            # check, exit 1 on drift
    py -3.14 tools/planning_source_pins.py --repin anygeometry.material_arrangement

Digests are of the files under this checkout's src/, whatever PYTHONPATH says.

Scope: ACCIDENTAL drift (an edited source, a pin added, dropped, moved or
mistyped). The tool reads the pin tables as source text and does not claim to
withstand a deliberate restructure of one, such as a table emptied or reassigned
by a statement that holds no digest. tests/test_planning_source_pins.py compares
the inventory here with the tables as built on import.

The check fails closed. Every 64-hex digest under src/ must name its source:
as a table row ('anygeometry.x': 'hex', 'anygeometry.x': ('hex', ...),
("x.py", "hex")), in a str literal that is exactly the 64 digits. A digest that
names no source is an error, unless its file is listed in NOT_CHECKED with
exactly those digests. The modules pinned per table are listed below too, so a
pin cannot silently vanish, move or be replaced. "x.py" keys belong to the
_dependencies.py table, and only they do.

--repin replaces only the named modules' digests, keeps all other bytes, and
writes nothing unless the rewritten files pass the check for those modules.
"""

import argparse
import ast
from collections import Counter
import hashlib
from pathlib import Path
import re
import sys

SRC = Path(__file__).resolve().parents[1] / 'src'
# The inventory is exact, by pin table (function.variable, [role] for a nested dict) and
# module (anygeometry.NAME, "." is anygeometry itself): a pin added, removed, moved,
# replaced or renamed is an error until this list is reviewed with it.
SOURCE_PINS = {
    'anygeometry/_planning_manifest.py': {
        '_MODEL_CALLER_SOURCE_PINS': (
            '. _translational_pairs arrangement_geometry batch_intersections intersections '
            'material_arrangement model nurbs_sweep_chart '),
        '_FILE_SOURCE_PINS': (
            '_planning_document_scope _planning_executor _planning_qualification '
            '_planning_stages interior_edges r3_source_stations r4_angular_patch '
            'r4_trim_membership '),
        '_ROLE_MODEL_CALLER_SOURCE_PINS[host]': (
            'arrangement_geometry batch_intersections boundary_contacts closure features '
            'intersections model nurbs_section_faces nurbs_sweep_chart plane_section_plate '
            'section_faces serialization '),
        '_ROLE_MODEL_CALLER_SOURCE_PINS[constructor]': (
            'closure features model nurbs_section_faces nurbs_sweep_chart plane_section_plate '
            'section_faces serialization '),
        '_bind_dormant_r4_entry.registered': (
            'member_arrangements r4_cap_contact_split r4_child_support r4_coincident_curve '
            'r4_coincident_cylinders r4_cone_cell_ordering r4_cone_graph_events '
            'r4_cone_graph_projection r4_cone_graph_trim r4_cone_interior r4_cone_support '
            'r4_cylinder_tangent_point r4_elliptic_curve r4_generated_event r4_interior_batch '
            'r4_nurbs_curve r4_oblique_sections r4_oblique_trim r4_orthogonal_cuts '
            'r4_orthogonal_trim r4_parallel_crossing r4_periodic_chart r4_quadric_station '
            'r4_retained_caps r4_ruling_contact_split r4_source_route r4_support_events '
            'r4_tangent_embedded r4_trim_membership '),
    },
    'anygeometry/nurbs_surface_intersection/_dependencies.py': {
        'PINS': (
            '_cert_exact_runtime errors nurbs plane_nurbs tolerance '),
    },
}
# Files whose digests this tool does not compare:
# (number, fingerprint of the digests in order, why).
NOT_CHECKED = {
    'anygeometry/_planning_child.py': (2, 'f7915d518f2c1cff', 'canary result digests'),
    'anygeometry/_planning_codec_registry.py': (3, 'f07cd9c8819114d1', 'runtime, header and profile identities'),
    'anygeometry/_planning_numpy_context.py': (2, '1dc31e50ee6bd2b7', 'installed NumPy source and binary'),
    'anygeometry/_planning_profiles.py': (9, '7f5e0c1ee69c0f70', 'retired diagnostic profile, kept stale on purpose'),
}
# Holders whose runtime check reads "x.py" itself, with CRLF read as LF.
LF_HOLDERS = {'anygeometry/nurbs_surface_intersection/_dependencies.py'}
_DIGEST = re.compile(r'(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])')
_KEY = re.compile(r'''['"](anygeometry(?:\.\w+)*|\w+\.py)['"]\s*[:,]\s*\(?\s*[rRbBuU]{0,2}['"]{1,3}\Z''')


def _literals(holder, data):
    """(text, [match], tree); the digests in the text and in the syntax tree must agree."""
    try:
        text = data.decode('utf-8')
        tree = ast.parse(data)
    except (UnicodeDecodeError, SyntaxError) as error:
        raise SystemExit(f'{holder}: not readable as UTF-8 Python: {error}')
    matches = list(_DIGEST.finditer(text))
    values = Counter()
    for node in ast.walk(tree):
        if type(node) is ast.Constant and type(node.value) is str:
            found = _DIGEST.findall(node.value)
            # The runtime compares the whole string: padding around a digest never matches.
            if found and holder not in NOT_CHECKED and found != [node.value]:
                raise SystemExit(f'{holder}:{node.lineno}: pin is not exactly 64 hex digits: {found[0][:16]}')
            values.update(found)
    written = Counter(match.group() for match in matches)
    if values != written:
        odd = (values - written) + (written - values)
        raise SystemExit(f'{holder}: digest split, escaped, bytes or outside a str literal: '
                         + ', '.join(sorted(digest[:16] for digest in odd)))
    return text, matches, tree


def _tables(node, table='', statement=None):
    """[(line, column, table, statement)] for every digest literal in the tree."""
    name = None
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        table = node.name
    elif isinstance(node, ast.Assign):
        name = ast.unparse(node.targets[0])
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
          and node.func.attr == 'update'):
        name = ast.unparse(node.func.value)
    if name:
        table, statement = f'{table}.{name}' if table else name, node
    if isinstance(node, ast.Constant) and type(node.value) is str and _DIGEST.fullmatch(node.value):
        return [(node.lineno, node.col_offset, table, statement)]
    if isinstance(node, ast.Dict):
        found, keys = [], []
        for key, value in zip(node.keys, node.values):
            word = key.value if isinstance(key, ast.Constant) else None
            nested = type(word) is str and not word.startswith('anygeometry') and not word.endswith('.py')
            found += _tables(value, f'{table}[{word}]' if nested else table, statement)
            keys += [word] if nested else []
        # Python keeps only the last of equal keys, so the earlier rows are never read.
        if found and len(keys) != len(set(keys)):
            raise SystemExit(f'line {node.lineno}: repeated key in pin table {table}')
        return found
    return [row for child in ast.iter_child_nodes(node) for row in _tables(child, table, statement)]


def _module(key):
    return 'anygeometry.' + key[:-3] if key.endswith('.py') else key


def _pins(holder, text, matches):
    """[(module, match)]; a digest that is not a table row naming its source is an error."""
    found = []
    for match in matches:
        key = _KEY.search(text, max(0, match.start() - 300), match.start())
        if not key:
            number = text.count('\n', 0, match.start()) + 1
            raise SystemExit(f'{holder}:{number}: digest {match.group()[:16]} names no source')
        # The dependency check reads its key as a file; every other table is keyed by module.
        if key.group(1).endswith('.py') != (holder in LF_HOLDERS):
            number = text.count('\n', 0, match.start()) + 1
            raise SystemExit(f'{holder}:{number}: wrong kind of key for this table: {key.group(1)}')
        found.append((_module(key.group(1)), match))
    return found


def _fingerprint(matches):
    return hashlib.sha256(','.join(match.group() for match in matches).encode()).hexdigest()[:16]


def _scan():
    """{holder: (text, [(module, match)])} for every file under SRC that holds source pins."""
    holders, unchecked, found = {}, {}, {}
    for path in sorted(SRC.rglob('*')):
        if not path.is_file() or path.suffix in ('.pyc', '.pyd', '.so'):
            continue
        data = path.read_bytes()
        holder = path.relative_to(SRC).as_posix()
        if path.suffix != '.py':
            if _DIGEST.search(data.decode('latin-1')):
                raise SystemExit(f'{holder}: digest in a file that is not Python')
            continue
        text, matches, tree = _literals(holder, data)
        if holder in NOT_CHECKED:
            unchecked[holder] = (len(matches), _fingerprint(matches))
        elif matches:
            holders[holder] = (text, _pins(holder, text, matches))
            written = {}
            rows = sorted(_tables(tree), key=lambda row: row[:2])
            for (_, _, table, statement), (module, _) in zip(rows, holders[holder][1], strict=True):
                found.setdefault((holder, table), Counter())[module] += 1
                if written.setdefault(table, statement) is not statement:
                    raise SystemExit(f'{holder}: pin table {table} is written in two places')
    for holder, (count, fingerprint, why) in NOT_CHECKED.items():
        if unchecked.get(holder) != (count, fingerprint):
            raise SystemExit(f'{holder}: digests differ from the {count} listed as unchecked ({why})')
    expected = {(holder, table): _inventory(names)
                for holder, tables in SOURCE_PINS.items() for table, names in tables.items()}
    if found != expected:
        changed = [f'{holder} {table}: {module} {found.get((holder, table), {}).get(module, 0)} rows, '
                   f'listed {expected.get((holder, table), {}).get(module, 0)}'
                   for holder, table in sorted({*found, *expected})
                   for module in sorted({*found.get((holder, table), ()), *expected.get((holder, table), ())})
                   if found.get((holder, table), {}).get(module, 0)
                   != expected.get((holder, table), {}).get(module, 0)]
        raise SystemExit('pin inventory changed: ' + '; '.join(changed))
    return holders


def _inventory(names):
    return Counter('anygeometry' if name == '.' else 'anygeometry.' + name for name in names.split())


def _source(module, literal=False):
    """The pinned module's file in THIS checkout (src/), never whichever copy is importable."""
    base = SRC.joinpath(*module.split('.'))
    path = base / '__init__.py' if base.is_dir() and not literal else base.with_suffix('.py')
    if not path.is_file():
        raise SystemExit('pinned module has no source in this checkout: ' + module)
    loaded = sys.modules.get(module)
    if loaded is not None and Path(loaded.__file__).resolve() != path.resolve():
        raise SystemExit(f'{module} is imported from {loaded.__file__}, not this checkout')
    return path


def _digest(holder, module, pending):
    path = _source(module, holder in LF_HOLDERS)
    data = pending.get(path.relative_to(SRC).as_posix())
    if data is None:
        data = path.read_bytes()
    if holder in LF_HOLDERS:
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def _drift(holders, pending):
    """[(holder, module, match, current digest)] for every pin that differs."""
    drift = []
    for holder, (_, pins) in holders.items():
        for module, match in pins:
            current = _digest(holder, module, pending)
            if current != match.group():
                drift.append((holder, module, match, current))
    return drift


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--repin', action='append', default=[], metavar='MODULE',
                        help='reviewed module whose pins are set to its current source digest')
    args = parser.parse_args(argv)
    holders = _scan()
    count = sum(len(pins) for _, pins in holders.values())
    known = {module for _, pins in holders.values() for module, _ in pins}
    unknown = sorted(set(args.repin) - known)
    if unknown:
        raise SystemExit('not a pinned module: ' + ', '.join(unknown))
    drift = _drift(holders, {})
    for holder, module, match, current in drift:
        number = holders[holder][0].count('\n', 0, match.start()) + 1
        print(f'{holder}:{number} {module}: pinned {match.group()[:16]} current {current[:16]}')
    if not args.repin:
        print(f'{count} pins, {len(drift)} drifted; '
              'not checked: ' + ', '.join(f'{n} {why}' for n, _, why in NOT_CHECKED.values()))
        return 1 if drift else 0
    pending = {}
    for holder, (text, _) in holders.items():
        changed = text
        for where, module, match, current in drift:
            if where == holder and module in args.repin:
                changed = changed[:match.start()] + current + changed[match.end():]  # same length
        if changed != text:
            pending[holder] = changed.encode('utf-8')
    # Validate the rewritten files before anything is written.
    after = dict(holders)
    for holder, data in pending.items():
        text, matches, _ = _literals(holder, data)
        after[holder] = (text, _pins(holder, text, matches))
    remaining = _drift(after, pending)
    stale = sorted({module for _, module, _, _ in remaining if module in args.repin})
    if stale:
        raise SystemExit('nothing written; still drifted after re-pin: ' + ', '.join(stale))
    before = Counter((holder, module) for holder, module, _, _ in drift)
    broken = Counter((holder, module) for holder, module, _, _ in remaining) - before
    if broken:
        raise SystemExit('nothing written; re-pin would drift: ' + ', '.join(sorted(m for _, m in broken)))
    for holder, data in pending.items():
        (SRC / holder).write_bytes(data)
    print(f'{len(remaining)} pins still drifted'
          + (': ' + ', '.join(sorted({module for _, module, _, _ in remaining})) if remaining else ''))
    return 1 if remaining else 0


if __name__ == '__main__':
    sys.exit(main())
