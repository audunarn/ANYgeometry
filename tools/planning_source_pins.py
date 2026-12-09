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
file is listed in NOT_SOURCE_PINS with exactly that many digests.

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
# Files whose digests are not pins of this checkout's sources: (number of digests, why).
NOT_SOURCE_PINS = {
    'anygeometry/_planning_child.py': (2, 'canary result digests'),
    'anygeometry/_planning_codec_registry.py': (3, 'runtime, header and profile identities'),
    'anygeometry/_planning_numpy_context.py': (2, 'installed NumPy source and binary'),
    'anygeometry/_planning_profiles.py': (9, 'obsolete diagnostic profile, kept stale on purpose'),
}
# Holders whose runtime check hashes the pinned file with CRLF read as LF.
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
        if type(node) is ast.Constant and type(node.value) in (str, bytes):
            value = node.value if type(node.value) is str else node.value.decode('latin-1')
            values.update(_DIGEST.findall(value))
    written = Counter(match.group() for match in matches)
    if values != written:
        odd = (values - written) + (written - values)
        raise SystemExit(f'{holder}: digest split, escaped or outside a literal: '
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


def _scan():
    """{holder: (text, [(module, match)])} for every file under SRC that holds source pins."""
    holders, exempt = {}, {}
    for path in sorted(SRC.rglob('*.py')):
        data = path.read_bytes()
        holder = path.relative_to(SRC).as_posix()
        text, matches = _literals(holder, data)
        if holder in NOT_SOURCE_PINS:
            exempt[holder] = len(matches)
        elif matches:
            holders[holder] = (text, _pins(holder, text, matches))
    for holder, (count, why) in NOT_SOURCE_PINS.items():
        if exempt.get(holder, 0) != count:
            raise SystemExit(f'{holder}: {exempt.get(holder, 0)} digests, expected {count} ({why})')
    return holders


def _source(module):
    """The pinned module's file in THIS checkout (src/), never whichever copy is importable."""
    base = SRC.joinpath(*module.split('.'))
    path = base / '__init__.py' if base.is_dir() else base.with_suffix('.py')
    if not path.is_file():
        raise SystemExit('pinned module has no source in this checkout: ' + module)
    loaded = sys.modules.get(module)
    if loaded is not None and Path(loaded.__file__).resolve() != path.resolve():
        raise SystemExit(f'{module} is imported from {loaded.__file__}, not this checkout')
    return path


def _digest(holder, module, pending):
    path = _source(module)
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
              f'{sum(n for n, _ in NOT_SOURCE_PINS.values())} digests listed as not source pins')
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
    for holder, data in pending.items():
        (SRC / holder).write_bytes(data)
    print(f'{len(remaining)} pins still drifted'
          + (': ' + ', '.join(sorted({module for _, module, _, _ in remaining})) if remaining else ''))
    return 1 if remaining else 0


if __name__ == '__main__':
    sys.exit(main())
