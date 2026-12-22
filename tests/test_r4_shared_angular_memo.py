"""A bound ``AngularLoop`` is shared by concurrent read-only users (the stored chart reuses it), so its memo may be
filled and evicted by another reader at any point of an enumeration of it (free-threaded CPython: ``RuntimeError:
dictionary changed size during iteration`` in ``_check_closure``).

No thread is started: the memo of a real loop is a ``dict`` subclass whose racing reader acts at the two points a
reader can interleave with the bounded expiry, whichever way it is written. A fill lands once an iteration of the
live memo has produced its first key (the unfixed code fails there); a second reader's eviction removes a key, and
fills another, right after the memo was copied (the fixed code must neither raise nor miss a key it removes). The
walks are the real ones, on a real loop of two spans: the verdicts, refusals and cancellations are those of a quiet
memo, and the memo keeps every other entry.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from anygeometry.exact_predicates import Canonical
from anygeometry.r4_angular_loop import AngularLoop, _Span
from anygeometry.r4_default_ordering import StoredChart
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cylinder

BAND = Fraction(1, 10)


def _loop(closed=True):
    """A loop of two rulings of a partial cylinder chart (a ruling up, then one down): closed, or with a connector
    half the radius long (the first ruling ends at height 1, the second starts at 1/2)."""
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 2.0, -0.5, 1.0)
    frame = tuple(tuple(Fraction(int(i == j)) for j in range(3)) for i in range(3))
    chart = StoredChart(1, support, (Fraction(0),) * 3, frame)

    def ruling(start, end):
        return _Span(chart, ((Fraction(1), Fraction(0), Fraction(start)), (Fraction(1), Fraction(0), Fraction(end))),
                     "polynomial")
    return AngularLoop(chart, (ruling(0, 1), ruling(1, 0) if closed else ruling(Fraction(1, 2), 0)), Fraction(0))


def _closed_keys():
    return [("closed", Fraction(k + 2), False) for k in range(64)]


def _fold_keys():
    return [("fold continuity", Fraction(k + 2)) for k in range(64)]


class _RacedMemo(dict):
    """The memo of a loop another reader is using. ``raced`` tells that the other reader acted."""

    def __init__(self, items, fill, victim):
        super().__init__(items)
        self.fill, self.victim, self.raced = fill, victim, False

    def __iter__(self):
        iterator = dict.__iter__(self)
        for first in iterator:
            self.raced = True
            dict.__setitem__(self, self.fill, True)      # a fill: the memo's size changes mid-iteration
            yield first
            break
        yield from iterator

    def copy(self):
        snapshot = dict(dict.items(self))
        self.raced = True
        dict.pop(self, self.victim, None)                # another reader's eviction got to the key first
        dict.__setitem__(self, self.fill, True)          # and another reader filled one
        return snapshot


def test_closure_expiry_survives_a_racing_reader():
    loop, stale = _loop(), _closed_keys()
    memo = _RacedMemo({**dict.fromkeys(stale, True), ("far", 0): "kept"},
                      fill=("closed", Fraction(-1), True), victim=stale[0])
    object.__setattr__(loop, "_memo", memo)
    loop._check_closure(Canonical(1), BAND)
    assert memo.raced
    assert memo.get(("closed", BAND, False)) is True
    assert not any(key in memo for key in stale)
    assert memo[("far", 0)] == "kept" and ("ends", 0, False) in memo


def test_fold_continuity_expiry_survives_a_racing_reader():
    loop, stale = _loop(), _fold_keys()
    memo = _RacedMemo({**dict.fromkeys(stale, True), ("far", 0): "kept"},
                      fill=("fold continuity", Fraction(-1)), victim=stale[0])
    object.__setattr__(loop, "_memo", memo)
    loop.require_fold_continuity(BAND)
    assert memo.raced
    assert memo.get(("fold continuity", BAND)) is True
    assert not any(key in memo for key in stale)
    assert memo[("far", 0)] == "kept"


def test_dropping_a_changed_loop_survives_a_racing_reader():
    loop, stale = _loop(), _closed_keys()[:8]
    # A snapshot that differs from the loop's own (an empty loop) is a storage change: its enclosures are dropped.
    memo = _RacedMemo({"snapshot": ((), ((), ("changed",))), **dict.fromkeys(stale, True)},
                      fill=("closed", Fraction(-1), True), victim=stale[0])
    object.__setattr__(loop, "_memo", memo)
    loop.spans[0]._memo["kept until the drop"] = 1
    with pytest.raises(TrimMembershipRefusal):
        loop._require_bound_storage()
    assert memo.raced
    assert not any(key in memo for key in stale)
    assert "snapshot" in memo and not loop.spans[0]._memo


class _Cancelled(Exception):
    pass


def test_refusal_and_cancellation_keep_the_memo():
    stale = _closed_keys()
    refused = _loop(closed=False)
    refused._memo.update(dict.fromkeys(stale, True))
    with pytest.raises(TrimMembershipRefusal):
        refused.require_closed(BAND)
    # The expiry happens only when a closure is certified: a refusal stores no certified set and drops nothing.
    assert ("closed", BAND, False) not in refused._memo
    assert all(key in refused._memo for key in stale)

    cancelled = _Cancelled()

    def check():
        raise cancelled
    stopped = _loop()
    stopped._memo.update(dict.fromkeys(stale, True))
    with pytest.raises(_Cancelled) as raised:
        stopped.require_closed(BAND, check)
    assert raised.value is cancelled
    assert ("closed", BAND, False) not in stopped._memo
    assert all(key in stopped._memo for key in stale)

    # The same loop, uncancelled, certifies its closure, stores it, and expires the 64 older entries.
    stopped.require_closed(BAND)
    assert stopped._memo[("closed", BAND, False)] is True
    assert not any(key in stopped._memo for key in stale)
