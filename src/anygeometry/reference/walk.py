"""Reference of the compiled ``walk_classify`` kernel: tri-state classification against kept boundary pieces.

The raw interface of ``native/_core.cpp`` (layout in ``native/include/walk.hpp``), with the same checks before anything is
written. It repeats ``WalkTree._inside`` of ``anygeometry.r4_walk_tree`` over a flat snapshot of the kept pieces, never adds
pieces, and answers -1 wherever the walk would have to look at a piece that is not kept.

``loops``: ``(L + 1,)`` whole offsets, ``loops[k]:loops[k + 1]`` are the rows of loop k. ``pieces``: ``(P, 7)`` or ``(P, 15)``
(one chart copy or five): exclusive end of the subtree (preorder, in the order the Python stack pops), low, high, first height,
last height, then (left, right) per copy. ``uv``: ``(n, 2)``. ``out``: ``(n,)``, written with 1.0 inside, 0.0 outside and
-1.0 unknown.
"""
from __future__ import annotations

import numpy as np

#: ``r4_walk_tree._VISITS`` (a test compares them): pieces entered per loop and query.
VISITS = 1024
_LEAD = 5
_COPIES = 5


def _buffer(value, name, writable=False):
    if not isinstance(value, np.ndarray) or value.dtype != np.float64:
        raise TypeError(f"{name} must be a float64 buffer")
    if not value.flags.c_contiguous or not value.flags.aligned or (writable and not value.flags.writeable):
        raise ValueError(f"{name} must be a C-contiguous, aligned{' and writable' if writable else ''} float64 buffer")
    return value


def _whole(values, limit):
    """The values as ints, or None when one is not a whole number in ``[0, limit]``."""
    if not np.all((values >= 0) & (values <= limit)) or np.any(values != np.floor(values)):
        return None
    return values.astype(np.int64).tolist()


def _prepare(loops, pieces):
    count, width = pieces.shape
    if width == _LEAD + 2:
        copies = 1
    elif width == _LEAD + 2 * _COPIES:
        copies = _COPIES
    else:
        raise ValueError("walk_classify: pieces need 7 (one chart copy) or 15 (five chart copies) columns")
    if len(loops) < 2:
        raise ValueError("walk_classify: loops needs at least one loop")
    offsets = _whole(loops, count)
    if offsets is None or any(b < a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("walk_classify: loop offsets must be whole, non-decreasing and within the pieces")
    if offsets[0] != 0 or offsets[-1] != count:
        raise ValueError("walk_classify: loop offsets must start at 0 and end at the number of pieces")
    low, high, heights = pieces[:, 1], pieces[:, 2], pieces[:, 3:5]
    if np.any(np.isnan(low)) or np.any(np.isnan(high)) or not np.all(low <= high) or not np.all(np.isfinite(heights)):
        raise ValueError("walk_classify: piece heights must be finite and its low/high ordered numbers")
    sides = pieces[:, _LEAD:]
    if np.any(np.isnan(sides)) or not np.all(sides[:, 0::2] <= sides[:, 1::2]):
        raise ValueError("walk_classify: piece sides must be ordered numbers")
    ends = _whole(pieces[:, 0], count)
    if ends is None and count:
        raise ValueError("walk_classify: subtree ends must be whole, after their piece and nested")
    ends = ends or []
    for begin, finish in zip(offsets, offsets[1:]):
        open_ends = []
        for index in range(begin, finish):
            while open_ends and open_ends[-1] <= index:
                open_ends.pop()
            if not index < ends[index] <= (open_ends[-1] if open_ends else finish):
                raise ValueError("walk_classify: subtree ends must be whole, after their piece and nested")
            if ends[index] > index + 1:
                open_ends.append(ends[index])
    return offsets, ends, copies


def _point(offsets, ends, rows, copies, u, v):
    if not (0. <= u <= 1. and 0. <= v <= 1.):
        return -1
    for loop, (begin, finish) in enumerate(zip(offsets, offsets[1:])):
        if begin == finish:
            return -1
        odd, visits, index = [False] * copies, 0, begin
        while index < finish:
            visits += 1
            if visits > VISITS:
                return -1
            row, end = rows[index], ends[index]
            if v < row[1] or v > row[2]:
                index = end
                continue
            sides = [(row[_LEAD + 2 * copy], row[_LEAD + 2 * copy + 1]) for copy in range(copies)]
            if any(left <= u <= right for left, right in sides):
                if end == index + 1:
                    return -1
                index += 1
                continue
            if (row[3] > v) != (row[4] > v):
                for copy, (left, _right) in enumerate(sides):
                    odd[copy] ^= u < left
            index = end
        holding = sum(odd)
        if holding > 1:
            return -1
        if (holding == 1) == bool(loop):
            return 0
    return 1


def walk_classify(loops, pieces, uv, out):
    loops, pieces = _buffer(loops, "loops"), _buffer(pieces, "pieces")
    uv, out = _buffer(uv, "uv"), _buffer(out, "out", writable=True)
    if loops.ndim != 1 or pieces.ndim != 2 or uv.ndim != 2 or uv.shape[1] != 2 or out.ndim != 1 or out.shape[0] != uv.shape[0]:
        raise ValueError("walk_classify: inconsistent buffer shapes")
    if any(np.shares_memory(out, other) for other in (loops, pieces, uv)):
        raise ValueError("walk_classify: out must not overlap an input")
    offsets, ends, copies = _prepare(loops, pieces)
    rows = pieces.tolist()
    for index, (u, v) in enumerate(uv.tolist()):
        out[index] = _point(offsets, ends, rows, copies, u, v)
