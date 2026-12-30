"""Reference of the compiled ``cover_count`` kernel: how many chart copies hold a query over kept boundary rows.

The raw interface of ``native/_core.cpp`` (layout in ``native/include/cover.hpp``), with the same checks before anything is
written. It repeats ``LoopCover.count`` of ``anygeometry.r4_loop_cover`` over a flat snapshot of its rows and compares only.

``rows``: ``(C, P, 6)``, per chart copy the ``P`` rows ``(u low, u high, v low, v high, v at start, v at end)`` of the closed
chain. ``queries``: ``(n, 4)`` boxes ``(u low, u high, v low, v high)`` or ``(n, 2)`` points (boxes of no area). ``out``: ``(n,)``,
written with the number of copies that hold the query, or -1.0 when the query meets a row or is not an ordered box of
numbers: the rows do not decide it (``LoopCover.count`` gives None).
"""
from __future__ import annotations

import numpy as np

_COLUMNS = 6


def _buffer(value, name, writable=False):
    if not isinstance(value, np.ndarray) or value.dtype != np.float64:
        raise TypeError(f"{name} must be a float64 buffer")
    if not value.flags.c_contiguous or not value.flags.aligned or (writable and not value.flags.writeable):
        raise ValueError(f"{name} must be a C-contiguous, aligned{' and writable' if writable else ''} float64 buffer")
    return value


def check_rows(rows):
    """Raise ``ValueError`` unless every row has ordered numbers as bounds and finite heights."""
    flat = rows.reshape(-1, _COLUMNS)
    if (np.any(np.isnan(flat[:, :4])) or not np.all(flat[:, 0] <= flat[:, 1]) or not np.all(flat[:, 2] <= flat[:, 3])):
        raise ValueError("cover_count: row bounds must be ordered numbers")
    if not np.all(np.isfinite(flat[:, 4:])):
        raise ValueError("cover_count: row heights must be finite")


def _query(rows, low_u, high_u, low_v, high_v):
    if not (low_u <= high_u and low_v <= high_v):
        return -1
    holding = 0
    for copy in rows:
        odd = False
        for left, right, low, high, first, last in copy:
            if high_v < low or low_v > high:
                continue
            if high_u < left:
                odd ^= (first > low_v) != (last > low_v)
            elif not low_u > right:
                return -1
        holding += odd
    return holding


def cover_count(rows, queries, out):
    rows, queries, out = _buffer(rows, "rows"), _buffer(queries, "queries"), _buffer(out, "out", writable=True)
    if (rows.ndim != 3 or rows.shape[2] != _COLUMNS or queries.ndim != 2 or queries.shape[1] not in (2, 4) or out.ndim != 1
            or out.shape[0] != queries.shape[0]):
        raise ValueError("cover_count: inconsistent buffer shapes")
    if any(np.shares_memory(out, other) for other in (rows, queries)):
        raise ValueError("cover_count: out must not overlap an input")
    check_rows(rows)
    copies = rows.tolist() if rows.size else []
    for index, query in enumerate(queries.tolist()):
        box = (query[0], query[0], query[1], query[1]) if len(query) == 2 else query
        out[index] = _query(copies, *box)
