"""What one strict audit remembers between its pairs: boxes and tangents of section curves, hulls of patches (``Work.memory``).

Every pair at a joint asks for the same points of the same curves. The values are pure functions of immutable geometry. Work is
charged as if each pair computed them itself, box for box, so verdicts, refusals for a used-up budget and the counts in the
report are those of an audit that remembers nothing.
"""
from __future__ import annotations


class _Kept(dict):
    """A process cache that is never emptied: the arcs of the curves of one audit."""

    def clear(self):
        pass


class _Watched:
    """A pair's value cache, and whether it was asked: what is found there is not charged, so the cost depends on the pair."""

    def __init__(self, cache):
        self.cache, self.asked = cache, False

    def __contains__(self, key):
        self.asked = True
        return key in self.cache

    def __getitem__(self, key):
        self.asked = True
        return self.cache[key]

    def update(self, values):
        self.asked = True
        self.cache.update(values)

    def __setitem__(self, key, value):
        self.cache[key] = value


def curve_value(name, curve, parameters, compute):
    """``compute()``: the box or tangent ``name`` of a section curve at ``parameters``."""
    from .plane_nurbs import CURRENT_WORK
    work = CURRENT_WORK.get()
    memory = getattr(work, 'memory', None)
    caches = 'tight_x_cache', 'chart_point_cache'
    if memory is None or any(type(getattr(work, name)) is not dict for name in caches):
        return compute()
    from .support_curves import _SECTIONS, _runtime_cache
    arcs = curve._arcs()                                                # charged where the process does not hold them (any more)
    key = name, curve.plane_record, id(curve.surface), curve.path, curve.domain, parameters, work.max_depth
    known = memory.get(key)
    if known is not None:
        value, boxes, subdivisions, _surface = known                    # the surface is kept, so its id stays its own
        if work.boxes + boxes > work.max_boxes:
            return compute()                                            # refuses where the budget runs out
        work.boxes += boxes
        work.subdivisions += subdivisions
        return value
    boxes, subdivisions = work.boxes, work.subdivisions
    watched = [_Watched(getattr(work, name)) for name in caches]
    try:
        for name, each in zip(caches, watched):
            setattr(work, name, each)
        value = compute()
    finally:
        for name, each in zip(caches, watched):
            setattr(work, name, each.cache)
    held = _runtime_cache('sections', _SECTIONS).get((curve.plane_record, curve.surface, curve.path))
    if held is arcs and not any(each.asked for each in watched):        # else the arcs were dropped and charged again on the way
        memory[key] = value, work.boxes - boxes, work.subdivisions - subdivisions, curve.surface
    return value


def remembered(work, key, compute, curves=()):
    """``compute(own)`` on a ``Work`` of its own, so that value and cost depend on the key alone. Every pair pays the whole cost;
    nothing is kept from a budget that ran out. ``curves``: the section curves that ``compute`` reads. Their arcs are asked for
    here, so every pair pays for those that the process does not hold, and ``compute`` finds them whatever the process drops."""
    from .plane_nurbs import CURRENT_WORK
    from .section_audit import Work
    from .support_curves import _RUNTIME_CACHE_BANK
    arcs = [((curve.plane_record, curve.surface, curve.path), curve._arcs()) for curve in curves]
    key = key, work.max_depth
    known = work.memory.get(key)
    if known is None or work.boxes + known[1] > work.max_boxes:
        own = Work(max(0, work.max_boxes - work.boxes), work.max_depth)
        own.memory = work.memory
        bank = work.memory.setdefault('bank', {})
        bank.setdefault('sections', _Kept()).update(arcs)
        token, banked = CURRENT_WORK.set(own), _RUNTIME_CACHE_BANK.set(bank)
        try:
            value = compute(own)
        finally:
            _RUNTIME_CACHE_BANK.reset(banked)
            CURRENT_WORK.reset(token)
            work.boxes += own.boxes
            work.subdivisions += own.subdivisions
            work.denied += own.denied
        if own.boxes <= own.max_boxes and not own.denied:
            work.memory[key] = value, own.boxes, own.subdivisions
        return value
    value, boxes, subdivisions = known
    work.boxes += boxes
    work.subdivisions += subdivisions
    return value


def patch_box(surface, box, net):
    """``surface.patch_bounds(box, net)[:2]``: the same exact box of the same controls, without the bound of the derivatives."""
    from .nurbs import _knot_interval
    from .plane_nurbs import CURRENT_WORK
    memory = getattr(CURRENT_WORK.get(), 'memory', None)
    known = {} if memory is None else memory.setdefault(('patches', id(surface)), (surface, {}))[1]
    if box not in known:
        controls = surface.knot_patch_hull(_knot_interval(*box[0], surface.u_range), _knot_interval(*box[1], surface.v_range), net)
        known[box] = tuple(tuple(pick(point[k] for point in controls) for k in range(3)) for pick in (min, max))
    return known[box]
