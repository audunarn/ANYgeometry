"""Every crossing that can be found in a model whose plan is refused; for display only.

:func:`anygeometry.plan_intersections` gives the whole plan or a refusal: one pair of overlapping plates, or one surface
without a qualified predicate, and there is no plan. That is right for a mesh, but it leaves nothing to look at.
:func:`survey_intersections` runs the same steps, goes on after each one that is refused, and names those.

It is no plan: another type, without checksums, that nothing can apply. Contract:

* Steps, tolerances and order are those of the exact serial planner, so where that one gives a plan, the survey has its
  arrangements and its contacts at faces, and ``refused`` is empty. Two routes that ``plan_intersections`` tries before
  that planner are not used here: the one of NURBS faces, whose crossings are listed in ``refused`` even where it has a
  plan, and the one for material that exists already.
* A crossing that is missing has an entry in ``refused`` with the face alone, or with both operands. Two things are left
  out without an entry: contacts between two beams, and the ports that neighbouring faces give each other when their
  synchronisation is refused (lines are then divided in other places; none is missing).
* A face whose material arrangement is refused has its lines in ``loose``, as they were found: not divided where they
  cross. Lines on its own boundary are left out there.

``reuse`` is the :class:`~anygeometry.IntersectionReuse` of the refused plan: steps that one finished are not calculated
again, and those of the survey help the next plan.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import GeometryError

__all__ = ("IntersectionSurvey", "RefusedIntersection", "survey_intersections")

#: What a step may refuse with. The predicates also meet singular or degenerate input (LinAlgError is a ValueError).
_REFUSALS = (ValueError, ArithmeticError)


@dataclass(frozen=True, slots=True)
class RefusedIntersection:
    """Operands whose crossings are unknown, as ``(kind, id)`` pairs, and why."""
    operands: tuple[tuple[str, int], ...]
    reason: str


@dataclass(frozen=True, slots=True)
class IntersectionSurvey:
    """The crossings that were found. ``loose`` holds ``(face_id, paths)`` of faces without an arrangement."""
    model_id: object
    revision: int
    arrangements: tuple
    loose: tuple
    contacts: tuple
    face_contacts: tuple
    refused: tuple[RefusedIntersection, ...]


class _Cancelled(BaseException):
    """Passes every handler of a refusal."""


class _Failed(BaseException):
    """The error of a caller's callback; passes every handler of a refusal."""


def survey_intersections(model, operands, *, policy, reuse=None):
    """The crossings between ``operands`` that can be found, and what could not be calculated. Read-only."""
    from .analytic_roots import root_isolation_memo
    from .batch_intersections import _policy, resolve_planning_mode, resolve_seam_policy
    from .intersection_reuse import IntersectionReuse, _active_context
    from .preparation_epochs import _epoch_plan_required

    policy = _policy(policy)
    if resolve_planning_mode(policy) != "exact" or _active_context() is not None or _epoch_plan_required(model):
        raise GeometryError("an intersection survey needs the default exact route")
    if policy.max_predicates is not None or policy.max_candidate_pairs is not None:
        raise GeometryError("an intersection survey takes no predicate or candidate-pair budget")
    if reuse is None:
        reuse = IntersectionReuse()
    elif type(reuse) is not IntersectionReuse:
        raise GeometryError("reuse must be an IntersectionReuse or None")
    seam = resolve_seam_policy(policy)
    reuse._opened()
    try:
        with root_isolation_memo():
            return reuse._plan(model, policy, "exact", None,
                               lambda session: _survey(model, tuple(operands), policy, seam, session))
    except _Cancelled:
        raise GeometryError("intersection planning cancelled") from None
    except _Failed as failure:
        raise failure.args[0]


def _operand_ids(model, operands):
    from .intersections import _normalize_operand
    faces, members = set(), set()
    for handle in {_normalize_operand(model, item) for item in operands}:
        if handle.kind == "face":
            faces.add(handle.id)
        elif handle.kind == "sheet":
            faces.update(model.face_uses[use].face_id for use in model.sheets[handle.id].face_use_ids)
        elif handle.kind == "member":
            members.add(handle.id)
        else:
            raise GeometryError("intersection batch operands must be faces, sheets or members")
    return sorted(faces), sorted(members)


def _apart(first, second, tolerance):
    return bool(np.any(first[1] < second[0] - tolerance) or np.any(second[1] < first[0] - tolerance))


def _survey(model, operands, policy, seam_policy, session):
    from .batch_intersections import (
        FacePointContact, _domain_bounds, _normalise_cells, _pair_paths, _synchronize_boundary_events)
    from .boundary_contacts import bilinear_boundary, plane_boundary_contacts
    from .intersection_candidates import swept_face_pairs
    from .material_arrangement import ArrangementPath, ArrangementPoint, MaterialDomain, arrange_material
    from .serialization import _decision_document as to_dict

    revision, checksum = model.revision, to_dict(model)["checksum"]["value"]
    if session is not None:
        session.failed = _Failed
    faces, members = _operand_ids(model, operands)
    refused = []

    def refuse(error, *operands):
        refused.append(RefusedIntersection(operands, str(error)))

    def check():
        callback = policy.cancellation_check
        if callback is not None:
            try:
                cancelled = callback() if session is None else session.poll(callback)
            except Exception as error:
                raise _Failed(error) from None
            if cancelled:
                raise _Cancelled

    domains, corners, boxes = {}, {}, {}
    for face in faces:
        check()
        try:
            domain = MaterialDomain.from_model(model, face)
            boxes[face] = _domain_bounds(domain)
            domains[face] = domain
        except _REFUSALS:
            try:
                points = bilinear_boundary(model, face)
            except _REFUSALS as error:
                refuse(error, ("face", face))
            else:
                corners[face] = points
                boxes[face] = np.min(points, axis=0), np.max(points, axis=0)
    lengths = {face: float(np.linalg.norm(hi - lo)) for face, (lo, hi) in boxes.items()}
    length, area = model.tolerance.effective_length, model.tolerance.effective_area
    traces, points = {face: [] for face in domains}, {face: [] for face in domains}
    face_contacts = []

    def pair(first, second):
        one, two = domains[first], domains[second]
        tolerance = length(max(lengths[first], lengths[second]))
        own = length(lengths[first]), length(lengths[second])

        def step(source, found):
            return _pair_paths(one, two, source, tolerance, check, point_contacts=found, face_tolerances=own,
                               route=None, corner_witness=True, cap_events=False)
        if session is None:
            touching = []
            curves = step(model, touching)
        else:
            curves, touching = session.face_pair(one, two, model, tolerance, own, check, step)
        for curve in curves:
            path = ArrangementPath(curve, owners=(first, second))
            traces[first].append(path)
            traces[second].append(path)
        for point in touching:
            face_contacts.append(FacePointContact((first, second), point, tolerance))
            for face in (first, second):
                points[face].append(ArrangementPoint(point))

    if policy.face_connections:
        for face, ring in corners.items():
            for other, domain in domains.items():
                check()
                tolerance = length(max(lengths[face], lengths[other]))
                if not _apart(boxes[face], boxes[other], tolerance):
                    try:
                        traces[other].extend(plane_boundary_contacts(model, face, ring, domain, tolerance, check))
                    except _REFUSALS as error:
                        refuse(error, ("face", face), ("face", other))
            for other in corners:
                if other > face and not _apart(boxes[face], boxes[other], length(max(lengths[face], lengths[other]))):
                    refuse("two warped plates have no qualified surface predicate", ("face", face), ("face", other))
        if len(domains) > 1:
            wide = max(length(size(lengths[face] for face in domains)) for size in (max, min))
            for first, second in swept_face_pairs({face: boxes[face] for face in domains}, wide, poll=check):
                check()
                if not _apart(boxes[first], boxes[second], length(max(lengths[first], lengths[second]))):
                    try:
                        pair(first, second)
                    except _REFUSALS as error:
                        refuse(error, ("face", first), ("face", second))

    contacts = _member_contacts(model, members, domains, corners, boxes, traces, points, session, check, refuse) \
        if policy.member_face_connections else ()

    arrangements, loose = [], []
    options = {} if seam_policy == "baseline" else {"seam_policy": seam_policy}
    for face, domain in domains.items():
        if not traces[face] and not points[face]:
            continue
        tolerance, area_tolerance = length(lengths[face]), area(lengths[face])

        def step():
            return arrange_material(domain, traces[face], tolerance=tolerance, area_tolerance=area_tolerance,
                                    points=points[face], cancellation_check=lambda: (check() or False), **options)
        try:
            arrangements.append(_normalise_cells(step() if session is None else session.arrangement(
                domain, traces[face], points[face], tolerance, area_tolerance, seam_policy, check, step)))
        except _REFUSALS as error:
            refuse(error, ("face", face))
            loose.append((face, tuple(path for path in traces[face] if not _on_boundary(domain, path, tolerance))))
    try:
        arrangements = _synchronize_boundary_events(arrangements, check, ())
    except _REFUSALS:
        pass
    if model.revision != revision or to_dict(model)["checksum"]["value"] != checksum:
        raise GeometryError("geometry changed during intersection planning")
    return IntersectionSurvey(model.model_id, revision, tuple(arrangements), tuple(loose), tuple(contacts),
                              tuple(face_contacts), tuple(refused))


def _member_contacts(model, members, domains, corners, boxes, traces, points, session, check, refuse):
    """The contacts of all beams at once, like the planner. Where that is refused: beam by beam, then face by face, with
    beams on a common line together, since they share their contacts."""
    from .arrangement_geometry import freeze_edge
    from .member_arrangements import plan_member_arrangements

    def contacts(selected, chosen):
        lines, spots = {face: [] for face in chosen}, {face: [] for face in chosen}
        _, found = plan_member_arrangements(
            model, set(selected), {face: domains[face] for face in chosen}, lines, spots, check, include_axis_axis=False,
            domain_bounds={face: boxes[face] for face in chosen}, skipped=lambda count: check(), reuse=session)
        for face in chosen:                      # only of a call that came to its end
            traces[face].extend(lines[face])
            points[face].extend(spots[face])
        return found

    if not members:
        return ()
    spans = {}
    if corners:
        for member in members:
            ends = [freeze_edge(model, use.edge_id).bounds() for use in model.member_edge_uses.values()
                    if use.member_id == member]
            if ends:
                spans[member] = np.min([lo for lo, _ in ends], axis=0), np.max([hi for _, hi in ends], axis=0)
    for member, span in spans.items():
        for face in corners:
            reach = model.tolerance.effective_length(max(float(np.linalg.norm(hi - lo)) for lo, hi in (span, boxes[face])))
            if not _apart(span, boxes[face], reach):
                refuse("beams at a warped plate have no qualified predicate", ("member", member), ("face", face))
    if not domains:
        return ()
    try:
        return contacts(members, domains)
    except _REFUSALS:
        pass
    result = []
    for group in _sharing_a_line(model, members):
        try:
            result += contacts(group, domains)
        except _REFUSALS:
            for face in domains:
                try:
                    result += contacts(group, (face,))
                except _REFUSALS as error:
                    for member in group:
                        refuse(error, ("member", member), ("face", face))
    return tuple(result)


def _sharing_a_line(model, members):
    """``members`` in groups that are connected by common edges."""
    groups = []                                  # (members, their edges)
    edges = {member: set() for member in members}
    for use in model.member_edge_uses.values():
        if use.member_id in edges:
            edges[use.member_id].add(use.edge_id)
    for member in members:
        group, lines = [member], edges[member]
        for other in [item for item in groups if not lines.isdisjoint(item[1])]:
            groups.remove(other)
            group, lines = other[0] + group, lines | other[1]
        groups.append((group, lines))
    return [sorted(group) for group, _ in groups]


def _on_boundary(domain, path, tolerance):
    from .arrangement_geometry import point_parameters
    return all(any(point_parameters(side.curve, position, tolerance=tolerance)
                   for loop in domain.boundaries for side in loop)
               for position in (path.curve.evaluate(at) for at in (.25, .5, .75)))
