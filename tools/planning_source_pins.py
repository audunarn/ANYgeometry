"""Check or re-pin the source SHA-256 pins held under src/.

The planner (src/anygeometry/_planning_manifest.py) declines qualified planning,
and nurbs_surface_intersection refuses to run, when a pinned source file differs
from its pin. A pin is a review gate, not a cache key: re-pin a module only
after reviewing its source change (for the planner: new direct or dynamic
GeometryModel calls that _MODEL_CALLER_EDGES or the role edges do not declare).

    py -3.14 tools/planning_source_pins.py            # check, exit 1 on drift
    py -3.14 tools/planning_source_pins.py --repin anygeometry.material_arrangement

Digests are of the files under this checkout's src/, whatever PYTHONPATH says.

The check fails closed. Every 64-hex digest under src/ must name its source:
either as a table row ('anygeometry.x': 'hex', 'anygeometry.x': ('hex', ...),
("x.py", "hex")) or, for the only digest on its line, by a trailing comment
"# pin: anygeometry.x". A digest that names no source is an error, unless its
file is listed in NOT_CHECKED with exactly those digests. The pins per file and
the comments are listed below too, so a pin cannot silently vanish or move.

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
# The inventory is exact: a pin added, removed, moved or no longer written as one
# literal is an error until this list is reviewed with it.
SOURCE_PINS = {
    'anygeometry/_planning_manifest.py': 65,
    'anygeometry/nurbs_surface_intersection/_dependencies.py': 5,
}
# The "# pin:" comments, in file order; a comment cannot redirect a pin by itself.
MARKED = {'anygeometry/_planning_manifest.py': (
    'r4_angular_patch', 'r4_trim_membership', '_planning_document_scope', '_planning_executor',
    '_planning_stages', '_planning_qualification', 'interior_edges', 'r3_source_stations')}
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
_MARK = re.compile(r'#\s*pin:\s*(anygeometry(?:\.\w+)*)\s*\Z')


def _literals(holder, data):
    """(text, [match]) for a file; the digests in the text and in the syntax tree must agree."""
    try:
        text = data.decode('utf-8')
        tree = ast.parse(data)
    except (UnicodeDecodeError, SyntaxError) as error:
        raise SystemExit(f'{holder}: not readable as UTF-8 Python: {error}')
    matches = list(_DIGEST.finditer(text))
    values = Counter()
    for node in ast.walk(tree):
        if type(node) is ast.Constant and type(node.value) is str:
            values.update(_DIGEST.findall(node.value))
    written = Counter(match.group() for match in matches)
    if values != written:
        odd = (values - written) + (written - values)
        raise SystemExit(f'{holder}: digest split, escaped, bytes or outside a str literal: '
                         + ', '.join(sorted(digest[:16] for digest in odd)))
    return text, matches


def _module(key):
    return 'anygeometry.' + key[:-3] if key.endswith('.py') else key


def _pins(holder, text, matches):
    """[(module, match)]; any digest that does not name exactly one source is an error."""
    found = []
    for match in matches:
        start = text.rfind('\n', 0, match.start()) + 1
        end = text.find('\n', match.end())
        line = text[start:len(text) if end < 0 else end].rstrip('\r')
        key = _KEY.search(text, max(0, match.start() - 300), match.start())
        mark = _MARK.search(line)
        names = {_module(key.group(1))} if key else set()
        if mark and len(_DIGEST.findall(line)) == 1:
            names.add(mark.group(1))
        if len(names) != 1:
            number = text.count('\n', 0, match.start()) + 1
            raise SystemExit(f'{holder}:{number}: digest {match.group()[:16]} '
                             + ('names two sources' if names else 'names no source'))
        found.append((names.pop(), match))
    return found


def _fingerprint(matches):
    return hashlib.sha256(','.join(match.group() for match in matches).encode()).hexdigest()[:16]


def _scan():
    """{holder: (text, [(module, match)])} for every file under SRC that holds source pins."""
    holders, unchecked = {}, {}
    for path in sorted(SRC.rglob('*')):
        if not path.is_file() or path.suffix in ('.pyc', '.pyd', '.so'):
            continue
        data = path.read_bytes()
        holder = path.relative_to(SRC).as_posix()
        if path.suffix != '.py':
            if _DIGEST.search(data.decode('latin-1')):
                raise SystemExit(f'{holder}: digest in a file that is not Python')
            continue
        text, matches = _literals(holder, data)
        if holder in NOT_CHECKED:
            unchecked[holder] = (len(matches), _fingerprint(matches))
        elif matches:
            holders[holder] = (text, _pins(holder, text, matches))
    for holder, (count, fingerprint, why) in NOT_CHECKED.items():
        if unchecked.get(holder) != (count, fingerprint):
            raise SystemExit(f'{holder}: digests differ from the {count} listed as unchecked ({why})')
    found = {holder: len(pins) for holder, (_, pins) in holders.items()}
    if found != SOURCE_PINS:
        raise SystemExit(f'pin inventory changed: found {found}, expected {SOURCE_PINS}')
    for holder, (text, _) in holders.items():
        marks = tuple(re.findall(r'#[ \t]*pin:[ \t]*anygeometry\.(\S+)', text))
        if marks != MARKED.get(holder, ()):
            raise SystemExit(f'{holder}: "# pin:" comments changed: {marks}')
    return holders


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
        text, matches = _literals(holder, data)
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
