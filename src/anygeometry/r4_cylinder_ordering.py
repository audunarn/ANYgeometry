"""Certified narrow-cylinder lifts and outgoing chart-jet order for the R4 experiment."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cmp_to_key
from itertools import combinations
import math
from math import isfinite

from .arrangement_geometry import BezierPath, LinePath
from .cylinder_angular_lifts import exact_ray
from .errors import GeometryError
from .exact_curves import EllipticArc
from .exact_predicates import Box, Canonical, L_MAX, _box_parts, _BudgetExhausted, exact, exact_dot, exact_vector
from .line_ranges import LineRange
from .r4_periodic_chart import anchor_chart, anchor_direction, full_turn_sector, require_extent
from .r4_trim_membership import (CylinderTrim, OrthogonalCylinderTrim, TrimMembershipRefusal, _bezier_value,
                                 _coordinates, oblique_trim_bound, record_trim_coverage)


_ZERO = Box(F(0), F(0))


@dataclass(frozen=True, slots=True)
class NativeEdge:
    endpoints: tuple
    direction: tuple[F, F]

    def keys(self):
        return tuple((exact_ray(x, y), z) for x, y, z in self.endpoints)


@dataclass(frozen=True, slots=True)
class UnjoinedCapEndpoint:
    native_key: tuple
    authored_key: tuple
    membership: str
    gap_squared: Box


class PartialCapIncidenceRefusal(TrimMembershipRefusal):
    """A finite cap contains a native end without an authored vertex incidence."""

    def __init__(self, face_id, plane_face_id, endpoint_keys, unjoined):
        self.plane_face_id = plane_face_id
        self.endpoint_keys = endpoint_keys
        self.unjoined = unjoined
        reason = ("partial cap has an unjoined native end" if len(unjoined) == 1 else
                  "partial cap has two free ends and no authored incidence")
        super().__init__(face_id, "partial_cap_incidence", reason)


@dataclass(frozen=True, slots=True)
class CylinderOrdering:
    trim: CylinderTrim
    native: tuple[NativeEdge, ...]
    hole_native: tuple[tuple[NativeEdge, ...], ...] = ()

    @property
    def sweep(self):
        return exact(self.trim.support.sweep_angle)

    @property
    def height(self):
        return exact(self.trim.support.height)

    @property
    def center(self):
        return exact(self.trim.support.start_angle) + self.sweep / 2

    def refuse(self, predicate, reason):
        raise TrimMembershipRefusal(self.trim.face_id, predicate, reason)


@dataclass(frozen=True, slots=True)
class Endpoint:
    ordering: CylinderOrdering
    curve: object
    parameter: F
    oriented: int
    native: NativeEdge | None = None

    def projected_key(self):
        point = self._point(Canonical(0))
        if any(coordinate.lo != coordinate.hi for coordinate in point):
            self.ordering.refuse("junction_incidence", "endpoint needs exact shared station identity")
        x, y, z = (coordinate.lo for coordinate in point)
        if not (x or y):
            self.ordering.refuse("junction_incidence", "endpoint lies on the cylinder axis")
        return exact_ray(x, y), z

    def _point(self, engine):
        if self.native is not None:
            return tuple(engine.box(value) for value in self.native.endpoints[int(self.parameter)])
        return _world_jet(engine, self.ordering, self.curve, self.parameter)[0]

    def jet(self, engine):
        if self.native is not None:
            return tuple(engine.box(self.oriented * value) for value in self.native.direction), (_ZERO, _ZERO)
        point, velocity, second = _world_jet(engine, self.ordering, self.curve, self.parameter)
        x, y, _ = point
        dx, dy, dz = velocity
        ddx, ddy, ddz = second
        radius_squared = _add(_square(x), _square(y))
        angular = _divide(_det((x, y), (dx, dy)), radius_squared)
        radial_rate = _add(_product(x, dx), _product(y, dy))
        acceleration = _divide(_sub(_det((x, y), (ddx, ddy)), _scale(_product(angular, radial_rate), 2)),
                               radius_squared)
        return ((_scale(angular, self.oriented / self.ordering.sweep),
                 _scale(dz, self.oriented / self.ordering.height)),
                (_scale(acceleration, 1 / self.ordering.sweep), _scale(ddz, 1 / self.ordering.height)))


def bind_ordering(model, face_id, trim):
    """Record source-oriented corner coordinates before freezing the curves."""
    sweep, height = exact(trim.support.sweep_angle), exact(trim.support.height)

    def bind(loop):
        native = []
        for occurrence in loop:
            indices = (model.oriented_start_vertex(occurrence), model.oriented_end_vertex(occurrence))
            endpoints = tuple(_coordinates(model.vertex_position(i), trim.origin, trim.frame) for i in indices)
            (x0, y0, z0), (x1, y1, z1) = endpoints
            if z0 == z1:
                orientation = 1 if x0*y1-y0*x1 > 0 else -1
                direction = (orientation / sweep, F(0))
            else:
                direction = (F(0), (z1-z0) / height)
            native.append(NativeEdge(endpoints, direction))
        return tuple(native)

    face = model.faces[face_id]
    return CylinderOrdering(trim, bind(face.loop), tuple(bind(loop) for loop in face.holes))


def _authored_loops(ordering, next_index, check):
    trim = ordering.trim
    sectors = (trim, *trim.holes)
    source_loops = (ordering.native, *ordering.hole_native)
    loops, orientations = [], []
    for index, (sector, edges) in enumerate(zip(sectors, source_loops, strict=True)):
        check()
        lower_cap = next(edge for edge in edges
                         if edge.endpoints[0][2] == edge.endpoints[1][2] == sector.heights[0])
        orientation = 1 if lower_cap.direction[0]*ordering.height > 0 else -1
        orientations.append(orientation)
        forward = orientation == (1 if index == 0 else -1)
        indices = range(next_index, next_index+len(edges))
        loops.append(tuple((i, forward) for i in (indices if forward else reversed(indices))))
        next_index += len(edges)
    return loops[0], tuple(loops[1:]), orientations[0]


def _ray_difference(engine, first, last):
    return engine.atan2(first.x*last.y-first.y*last.x, first.x*last.x+first.y*last.y)


def _sector_area(engine, ordering, sector, height):
    angle = _ray_difference(engine, *sector.sides)
    return _scale(angle, height/abs(ordering.sweep*ordering.height))


def _authored_world_area_box(engine, trim, check):
    if oblique_trim_bound(trim):
        from .r4_oblique_trim import _authored_chart_area

        scale = abs(exact(trim.support.sweep_angle)*exact(trim.support.height))
        return _scale(_authored_chart_area(engine, trim), scale*trim.radius)

    area = _ZERO
    if type(trim) is OrthogonalCylinderTrim:
        anchor = trim.sides[0]
        angles = {}
        for index, loop in enumerate(trim.projected_loops):
            check()
            signed = _ZERO
            # Green's formula integrates azimuth against height on the cylinder.
            for (ray, start), (_, end) in loop:
                if start == end:
                    continue
                if ray not in angles:
                    angles[ray] = _ray_difference(engine, anchor, ray)
                signed = _add(signed, _scale(angles[ray], end-start))
            if signed.lo <= 0 <= signed.hi:
                raise _BudgetExhausted()
            piece = signed if signed.lo > 0 else _scale(signed, -1)
            area = _add(area, piece) if index == 0 else _sub(area, piece)
    else:
        for index, sector in enumerate((trim, *trim.holes)):
            check()
            piece = _scale(_ray_difference(engine, *sector.sides), sector.heights[1]-sector.heights[0])
            area = _add(area, piece) if index == 0 else _sub(area, piece)
    return _scale(area, trim.radius)


def authored_world_area(trim, area_tolerance, check, *, claimed=None):
    """Round the physical area of the authored region within its world tolerance.

    A supplied claim is checked against the physical enclosure. Return None for
    a disproved claim.
    """
    tolerance = exact(area_tolerance)
    if claimed is not None and not isfinite(claimed):
        return None
    for level in range(L_MAX+1):
        check()
        try:
            area = _authored_world_area_box(Canonical(level), trim, check)
        except _BudgetExhausted:
            continue
        if area.lo <= 0:
            continue
        try:
            output = float((area.lo+area.hi)/2) if claimed is None else claimed
        except OverflowError:
            break
        value = exact(output)
        if max(abs(value-area.lo), abs(value-area.hi)) <= tolerance:
            return output
        if claimed is not None and (value+tolerance < area.lo or value-tolerance > area.hi):
            return None
    raise TrimMembershipRefusal(trim.face_id, "physical_area", "area or output error cannot be certified")


def _certify_authored_sector_order(ordering, paths, loops, check):
    from .material_arrangement import _walk_cycles

    native_edges = tuple(edge for group in (ordering.native, *ordering.hole_native) for edge in group)
    indices, endpoint_indices, outgoing = {}, [], []
    for index, (path, native) in enumerate(zip(paths, native_edges, strict=True)):
        ends = []
        for parameter, key in enumerate(native.keys()):
            check()
            vertex = indices.setdefault(key, len(indices))
            if vertex == len(outgoing):
                outgoing.append([])
            forward = parameter == 0
            endpoint = Endpoint(ordering, path.curve, F(parameter), 1 if forward else -1, native)
            outgoing[vertex].append((endpoint, None, index, forward))
            ends.append(vertex)
        endpoint_indices.append(tuple(ends))
    if any(len(incidence) != 2 for incidence in outgoing):
        ordering.refuse("cycle_cover", "authored cylinder loops share a projected vertex")
    order_outgoing(ordering, outgoing, check)
    walked = []
    _walk_cycles(paths, endpoint_indices, outgoing, check, walked.append)
    expected = {frozenset(loop) for loop in loops}
    expected.update(frozenset((edge, not forward) for edge, forward in loop) for loop in loops)
    if {frozenset(loop) for loop in walked} != expected:
        ordering.refuse("cycle_cover", "ordered half-edges disagree with the authored cylinder loops")


def authored_sector_cell(ordering, paths, tolerance, area_tolerance, check):
    """Use the source-bound rectangular chart loops as one material cell."""
    trim = ordering.trim
    outer, holes, orientation = _authored_loops(ordering, 0, check)
    _certify_authored_sector_order(ordering, paths, (outer, *holes), check)
    tolerance, area_tolerance = exact(tolerance), exact(area_tolerance)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        area = _ZERO
        try:
            for index, sector in enumerate((trim, *trim.holes)):
                check()
                axial = sector.heights[1]-sector.heights[0]
                piece = _sector_area(engine, ordering, sector, axial)
                area = _add(area, piece) if index == 0 else _sub(area, piece)
        except _BudgetExhausted:
            continue
        output = float((area.lo+area.hi)/2)
        if (area.lo > tolerance*tolerance
                and max(abs(exact(output)-area.lo), abs(exact(output)-area.hi)) <= area_tolerance):
            record_trim_coverage("admitted:authored_cylinder_cycles")
            return outer, holes, output, orientation
    ordering.refuse("cycle_cover", "authored cylinder material area could not be certified")


def _world_for_local(ordering, local):
    return tuple(o + exact_dot(local, column)
                 for o, column in zip(ordering.trim.origin, zip(*ordering.trim.frame, strict=True), strict=True))


def _authored_rulings(ordering):
    return {
        edge.keys()[0][0]: edge.endpoints[0][:2] for edge in ordering.native
        if edge.endpoints[0][2] != edge.endpoints[1][2]
    }


def _require_authored_cap_endpoints(ordering, event, rulings, check):
    """Retain both identities without turning a proximity band into a weld."""
    if all(endpoint.kind != "native" for endpoint in event.endpoints):
        return
    first, second = event.endpoints
    sides = ordering.trim.sides if first.angle.hi < second.angle.lo else ordering.trim.sides[::-1]
    unjoined = []
    for endpoint, ray in zip(event.endpoints, sides, strict=True):
        check()
        if endpoint.kind != "native":
            continue
        authored = _world_for_local(ordering, (*rulings[ray], event.height))
        components = tuple(_square(Box(box.lo-value, box.hi-value))
                           for box, value in zip(endpoint.world, authored, strict=True))
        gap = Box(sum(component.lo for component in components), sum(component.hi for component in components))
        unjoined.append(UnjoinedCapEndpoint(endpoint.station_key, (ray, event.height), endpoint.membership, gap))
    raise PartialCapIncidenceRefusal(ordering.trim.face_id, event.plane_face_id,
                                    tuple(endpoint.station_key for endpoint in event.endpoints), tuple(unjoined))


def _validate_cap(ordering, event, curve, tolerance, check):
    from .r4_generated_event import validate_event
    from .r4_support_events import R4SupportRefusal

    try:
        return validate_event(event, ordering.trim, curve, tolerance, check)
    except R4SupportRefusal as error:
        raise TrimMembershipRefusal(ordering.trim.face_id, "cap_event", str(error)) from error


def preflight_cap_incidence(ordering, event, check):
    """Prove complete incidence before either owner attempts a cap arrangement."""
    if ordering is None:
        raise TrimMembershipRefusal(event.face_id, "cap_event", "cap has no authored cylinder ordering")
    validated = _validate_cap(ordering, event, event.curve, event.decision_tolerance, check)
    _require_authored_cap_endpoints(ordering, validated, _authored_rulings(ordering), check)


def _trace_pieces(ordering, boundaries, traces, tolerance, check):
    """Derive frozen output pieces from exact heights and authored finite rulings."""
    if any(path.event is None or path.source_edge is not None or path.decomposition for path in traces):
        ordering.refuse("junction_incidence", "generated cylinder path lacks an authoritative cap event")
    trim = ordering.trim
    rulings = _authored_rulings(ordering)
    caps = {}
    for path in traces:
        check()
        event = _validate_cap(ordering, path.event, path.curve, tolerance, check)
        height = event.height
        if not trim.heights[0] < height < trim.heights[1]:
            ordering.refuse("junction_incidence", "transverse cap does not strictly split the authored sector")
        _require_authored_cap_endpoints(ordering, event, rulings, check)
        if set(event.rays) != set(trim.sides) or len(event.rays) != 2:
            ordering.refuse("junction_incidence", "transverse cap does not span both finite rulings")
        points = tuple(_coordinates(p, trim.origin, trim.frame) for p in event.source_vertices)
        expected = tuple((*rulings[ray], height) for ray in event.rays)
        if points != expected:
            ordering.refuse("junction_incidence", "cap source vertices do not equal the authored ruling stations")
        if height in caps:
            previous, native = caps[height]
            if path.event != previous.event or path.curve is not previous.curve:
                ordering.refuse("junction_incidence", "same height has distinct cap event ownership")
            caps[height] = (replace(previous, owners=tuple(sorted(set(previous.owners + path.owners))),
                                    member_ids=tuple(sorted(set(previous.member_ids + path.member_ids)))), native)
            continue
        sign = 1 if event.rays == trim.sides else -1
        caps[height] = (path, NativeEdge(points, (sign / ordering.sweep, F(0))))

    elevations = tuple(sorted(caps))
    pieces = []
    for path, source in zip(boundaries, ordering.native, strict=True):
        check()
        (x, y, start), (_, _, end) = source.endpoints
        if start == end:
            pieces.append((path, source))
            continue
        middle = tuple(h for h in elevations if min(start,end)<h<max(start,end))
        if end<start:
            middle = middle[::-1]
        cuts = (start, *middle, end)
        for a, b in zip(cuts, cuts[1:]):
            check()
            local = ((x, y, a), (x, y, b))
            world = tuple(tuple(float(value) for value in _world_for_local(ordering, point)) for point in local)
            pieces.append((replace(path, curve=LinePath(*world)), NativeEdge(local, source.direction)))
    pieces.extend(caps.values())
    return pieces, (trim.heights[0], *elevations, trim.heights[1])


def generated_embedding(ordering, boundaries, traces, tolerance, check):
    """Bind a generated graph to exact projected vertex keys before half-edge order."""
    tolerance = exact(tolerance)
    if tolerance <= 0:
        ordering.refuse("junction_incidence", "generated cylinder split needs a positive length tolerance")
    try:
        pieces, levels = _trace_pieces(ordering, boundaries, traces, tolerance, check)
    except OverflowError as error:
        raise TrimMembershipRefusal(ordering.trim.face_id, "junction_incidence", "output station is not representable") from error
    return (*embed_generated_pieces(ordering,pieces,tolerance,check),levels)


def embed_generated_pieces(ordering, pieces, tolerance, check):
    """Verify the emitted endpoint proxies of an exact source graph."""
    if tolerance <= 0:
        ordering.refuse("junction_incidence", "generated cylinder split needs a positive length tolerance")
    canonical, errors, node_ids, outgoing = {}, {}, {}, []
    paths, endpoint_indices = [], []
    for index, (path, native) in enumerate(pieces):
        points = []
        paths.append(path)
        for t, key, point in zip((0, 1), native.keys(), native.endpoints, strict=True):
            check()
            if canonical.setdefault(key, point) != point:
                ordering.refuse("junction_incidence", "one projected key has different authored stations")
            try:
                rounded = _coordinates(path.curve.evaluate(float(t)), ordering.trim.origin, ordering.trim.frame)
            except (GeometryError, OverflowError) as error:
                raise TrimMembershipRefusal(ordering.trim.face_id, "junction_incidence", "invalid rounded station") from error
            error = sum(abs(a-b) for a, b in zip(rounded, point, strict=True))
            if error > tolerance:
                ordering.refuse("junction_incidence", "rounded endpoint exceeds the canonical node tolerance")
            errors[key] = max(errors.get(key, F(0)), error)
            vertex = node_ids.setdefault(key, len(node_ids))
            if vertex == len(outgoing):
                outgoing.append([])
            forward = t == 0
            source = Endpoint(ordering, path.curve, F(t), 1 if forward else -1, native)
            outgoing[vertex].append((source, None, index, forward))
            points.append(vertex)
        endpoint_indices.append(tuple(points))

    for first, second in combinations(canonical, 2):
        check()
        separation = sum((a-b)**2 for a, b in zip(canonical[first], canonical[second], strict=True))
        if separation <= (tolerance + errors[first] + errors[second])**2:
            ordering.refuse("junction_incidence", "distinct exact nodes may merge after coordinate rounding")
    order_outgoing(ordering, outgoing, check)
    record_trim_coverage("admitted:generated_cylinder_embedding")
    return tuple(paths), tuple(endpoint_indices), outgoing, tuple(node_ids)


def strip_corners(ordering, vertices):
    """Return turn indices of one rectangle without dropping source occurrences."""
    from .r4_trim_membership import _det as ray_det

    left,right = ordering.trim.sides
    if len(vertices)<4:
        ordering.refuse("cycle_cover","strip has fewer than four boundary occurrences")
    for ray,_ in vertices:
        if ray_det(left,ray)<0 or ray_det(ray,right)<0:
            ordering.refuse("cycle_cover","strip vertex escapes the authored minor wedge")
    steps = []
    for (a,low),(b,high) in zip(vertices,(*vertices[1:],vertices[0]),strict=True):
        if low==high and a!=b:
            step = (1 if ray_det(a,b)>0 else -1,0)
        elif a==b and a in (left,right) and low!=high:
            step = (0,1 if high>low else -1)
        else:
            ordering.refuse("cycle_cover","strip side is neither a finite ruling nor a cap piece")
        steps.append(step)
    turns = tuple(i for i,step in enumerate(steps) if step!=steps[i-1])
    if len(turns)!=4 or any(bool(steps[i][0])==bool(steps[i-1][0]) for i in turns):
        ordering.refuse("cycle_cover","strip does not have four monotone sides")
    corners = tuple(vertices[i] for i in turns)
    low,high = min(z for _,z in corners),max(z for _,z in corners)
    if low==high or set(corners)!={(ray,z) for ray in (left,right) for z in (low,high)}:
        ordering.refuse("cycle_cover","strip turns do not close the four exact corners")
    return turns


def generated_cells(ordering, chains, endpoint_indices, keys, levels, tolerance, area_tolerance, check):
    """Check the certified cycles are exactly the strips in the authored sector."""
    angular = {ray:index for index,ray in enumerate(ordering.trim.sides)}
    sign = 1 if ordering.sweep * ordering.height > 0 else -1

    def rectangle(vertices):
        return tuple((angular[vertices[i][0]],vertices[i][1]) for i in strip_corners(ordering,vertices))

    def signed_area(points):
        return sign * sum(x0*z1-x1*z0 for (x0, z0), (x1, z1) in zip(points, (*points[1:], points[0]))) / 2

    strips = set(zip(levels, levels[1:]))
    cells, outside = [], 0
    for chain in chains:
        check()
        vertices = tuple(keys[endpoint_indices[index][int(not forward)]] for index,forward in chain)
        corners = rectangle(vertices)
        area = signed_area(corners)
        if area < 0:
            if area != levels[0]-levels[-1]:
                ordering.refuse("cycle_cover", "exterior cycle does not bound the whole sector")
            outside += 1
            continue
        low, high = min(z for _, z in corners), max(z for _, z in corners)
        if (low,high) not in strips or area!=high-low:
            ordering.refuse("cycle_cover", "embedded cycle is not one of the exact adjacent strips")
        strips.remove((low, high))
        cells.append((chain, low, high))
    if strips or outside != 1:
        ordering.refuse("cycle_cover", "embedded cycles do not cover the authored sector exactly")

    start, end = ordering.trim.sides
    det, dot = start.x*end.y-start.y*end.x, start.x*end.x+start.y*end.y
    if ordering.trim.holes:
        return _generated_holed_cells(ordering, cells, len(endpoint_indices), tolerance, area_tolerance, check)
    minimum_height = min(b-a for a, b in zip(levels, levels[1:]))
    tolerance, area_tolerance = exact(tolerance), exact(area_tolerance)
    chart_scale = abs(ordering.sweep*ordering.height)
    for level in range(L_MAX + 1):
        check()
        try:
            angle = Canonical(level).atan2(det, dot)
        except _BudgetExhausted:
            continue
        area = _scale(angle, (levels[-1]-levels[0])/chart_scale)
        candidate = float((area.lo+area.hi)/2)
        if (angle.lo * minimum_height / chart_scale > tolerance*tolerance
                and max(abs(exact(candidate)-area.lo), abs(exact(candidate)-area.hi)) <= area_tolerance):
            orientation = signed_area(rectangle(tuple(edge.keys()[0] for edge in ordering.native)))
            return tuple((chain, ()) for chain, _, _ in cells), candidate, -1 if orientation < 0 else 1
    ordering.refuse("cycle_cover", "strip area or reported total area cannot be certified")


def _generated_holed_cells(ordering, cells, path_count, tolerance, area_tolerance, check):
    """Bind each complete hole to the one strip that strictly contains its axial extent."""
    trim = ordering.trim
    _, holes, orientation = _authored_loops(ordering, path_count-len(ordering.native), check)
    owners = [[] for _ in cells]
    for hole, chain in zip(trim.holes, holes, strict=True):
        check()
        containing = [i for i, (_, low, high) in enumerate(cells) if low < hole.heights[0] < hole.heights[1] < high]
        if len(containing) != 1:
            ordering.refuse("cycle_cover", "hole has no unique containing transverse strip")
        owners[containing[0]].append((hole, chain))
    tolerance, area_tolerance = exact(tolerance), exact(area_tolerance)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        area = _ZERO
        try:
            strip_areas = []
            for (_, low, high), owned in zip(cells, owners, strict=True):
                check()
                strip = _sector_area(engine, ordering, trim, high-low)
                for hole, _ in owned:
                    check()
                    strip = _sub(strip, _sector_area(engine, ordering, hole, hole.heights[1]-hole.heights[0]))
                strip_areas.append(strip)
                area = _add(area, strip)
        except _BudgetExhausted:
            continue
        output = float((area.lo+area.hi)/2)
        if (all(piece.lo > tolerance*tolerance for piece in strip_areas)
                and max(abs(exact(output)-area.lo), abs(exact(output)-area.hi)) <= area_tolerance):
            result = tuple((chain, tuple(hole for _, hole in owned))
                           for (chain, _, _), owned in zip(cells, owners, strict=True))
            record_trim_coverage("admitted:generated_holed_cylinder_strips")
            return result, output, orientation
    ordering.refuse("cycle_cover", "holed strip area or reported total area cannot be certified")


def _sincos(engine, phase):
    return (_ZERO, engine.box(1)) if not phase else engine.sincos(phase)


def _chart_center(engine, ordering):
    if abs(ordering.sweep) > 3:
        ordering.refuse("angular_lift", "wide or full turns require an explicit periodic seam identity")
    sine, cosine = _sincos(engine, ordering.center)
    if any(_add(_scale(cosine, ray.x), _scale(sine, ray.y)).lo <= 0 for ray in ordering.trim.sides):
        raise _BudgetExhausted()
    return sine, cosine


def certify_lift(ordering, tolerance):
    """Prove the whole authored minor wedge fits one continuous angular chart."""
    periodic = full_turn_sector(ordering.trim)
    if periodic:
        require_extent(ordering.trim,tolerance)
        direction = anchor_direction(ordering.trim)
    for level in range(L_MAX + 1):
        try:
            engine = Canonical(level)
            if periodic:
                anchor_chart(engine,ordering.trim,direction)
            else:
                _chart_center(engine, ordering)
        except _BudgetExhausted:
            continue
        record_trim_coverage("admitted:cylinder_lift")
        return
    ordering.refuse("angular_lift", "authored wedge cannot be separated from the chart lift cut")


def lifted_coordinates(ordering, curve, parameter):
    """Return certified chart-coordinate enclosures of the stored finite station."""
    parameter = exact(parameter)
    if not 0 <= parameter <= 1:
        ordering.refuse("angular_lift", "station is outside the finite source curve")
    periodic = full_turn_sector(ordering.trim)
    if periodic:
        direction = anchor_direction(ordering.trim)
    for level in range(L_MAX + 1):
        engine = Canonical(level)
        try:
            if periodic:
                sine, cosine, offset = anchor_chart(engine,ordering.trim,direction)
            else:
                sine, cosine = _chart_center(engine, ordering)
                offset = engine.box(F(1,2))
            (x, y, z), _, _ = _world_jet(engine, ordering, curve, parameter)
            forward = _add(_product(x, cosine), _product(y, sine))
            if forward.lo <= 0:
                continue
            lateral = _sub(_product(y, cosine), _product(x, sine))
            delta = engine.atan2(lateral, forward)
            return _add(offset, _scale(delta, 1 / ordering.sweep)), _scale(z, 1 / ordering.height)
        except _BudgetExhausted:
            continue
    ordering.refuse("angular_lift", "finite station does not have a proved common local lift")


def _add(a, b):
    return Box(a.lo+b.lo, a.hi+b.hi)


def _sub(a, b):
    return Box(a.lo-b.hi, a.hi-b.lo)


def _scale(box, scale):
    return Box(*sorted((box.lo*scale, box.hi*scale)))


def _ordered(box):
    """``(lo, hi, sign)`` of an ordered ``Box`` of plain ``Fraction`` endpoints with plain ``int`` parts, else None.

    ``sign`` is 1 if ``lo >= 0``, -1 if ``hi <= 0`` and 0 for a straddle; nothing else is admitted (subclasses,
    other numeric types, numpy parts, reversed endpoints), and no operand code runs while deciding.
    """
    parts = _box_parts(box)
    if parts is None:
        return None
    ln, _, hn, _ = parts
    return box.lo, box.hi, 1 if ln >= 0 else -1 if hn <= 0 else 0


def _product(a, b):
    x = _ordered(a)
    y = x and _ordered(b)
    if not y:
        corners = a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi
        return Box(min(corners), max(corners))
    # Ordered boxes: the extreme corners follow from the signs, so only those two products are formed.
    (alo, ahi, s), (blo, bhi, t) = x, y
    if s > 0:
        lo, hi = (alo*blo, ahi*bhi) if t > 0 else (ahi*blo, alo*bhi) if t < 0 else (ahi*blo, ahi*bhi)
    elif s < 0:
        lo, hi = (alo*bhi, ahi*blo) if t > 0 else (ahi*bhi, alo*blo) if t < 0 else (alo*bhi, alo*blo)
    elif t:
        lo, hi = (alo*bhi, ahi*bhi) if t > 0 else (ahi*blo, alo*blo)
    else:
        lo, hi = min(alo*bhi, ahi*blo), max(alo*blo, ahi*bhi)
    # All four corners are equal only when a factor is [0, 0] (or both are points): min and max then pick one object.
    return Box(lo, lo if lo == hi else hi)


def _divide(a, b):
    if not (b.lo > 0 or b.hi < 0):
        raise _BudgetExhausted()
    return _product(a, Box(1/b.hi, 1/b.lo))


def _square(a):
    x, y = a.lo**2, a.hi**2
    return Box(min(x, y) if a.lo > 0 or a.hi < 0 else F(0), max(x, y))


def _det(first, second):
    return _sub(_product(first[0], second[1]), _product(first[1], second[0]))


def _differences(controls):
    degree = len(controls) - 1
    return tuple(tuple(degree*(b-a) for a, b in zip(p, q, strict=True)) for p, q in zip(controls, controls[1:]))


def _world_jet(engine, ordering, curve, parameter):
    """Local Cartesian point and first two derivatives from the stored source."""
    trim = ordering.trim
    from .rational_conic_span import RationalConicSpan
    if type(curve) is RationalConicSpan:
        point, first, second = curve.exact_jet(parameter)
        return (tuple(engine.box(value) for value in _coordinates(point, trim.origin, trim.frame)),
                *(tuple(engine.box(exact_dot(row, basis)) for basis in trim.frame) for row in (first, second)))
    if type(curve) in (LinePath,LineRange,BezierPath):
        if type(curve) is LineRange:
            controls = tuple(curve.exact_point(t) for t in (0,1))
        else:
            controls = (curve.start,curve.end) if type(curve) is LinePath else curve.controls
        local = tuple(_coordinates(p, trim.origin, trim.frame) for p in controls)
        first = _differences(local)
        second = _differences(first)
        return tuple(tuple(engine.box(x) for x in (_bezier_value(net, parameter) if net else (0, 0, 0)))
                     for net in (local, first, second))
    if type(curve) is EllipticArc:
        sweep = exact(curve.sweep_angle)
        sine, cosine = _sincos(engine, exact(curve.start_angle) + parameter*sweep)
        center = _coordinates(curve.center, trim.origin, trim.frame)
        u = tuple(exact_dot(curve.u_vector, basis) for basis in trim.frame)
        v = tuple(exact_dot(curve.v_vector, basis) for basis in trim.frame)
        radius = tuple(_add(_scale(cosine, a), _scale(sine, b)) for a, b in zip(u, v, strict=True))
        point = tuple(_add(engine.box(c), r) for c, r in zip(center, radius, strict=True))
        first = tuple(_scale(_sub(_scale(cosine, b), _scale(sine, a)), sweep) for a, b in zip(u, v, strict=True))
        return point, first, tuple(_scale(r, -sweep*sweep) for r in radius)
    from .nurbs import NurbsCurve
    if type(curve) is NurbsCurve and curve.dimension==3:
        from .r4_nurbs_curve import exact_station_jet

        point, first, second = exact_station_jet(curve,parameter)
        return (tuple(engine.box(value) for value in _coordinates(point,trim.origin,trim.frame)),
                *(tuple(engine.box(exact_dot(row,basis)) for basis in trim.frame) for row in (first,second)))
    from .exact_curves import CylinderIntersectionCurve
    if type(curve) is CylinderIntersectionCurve and curve.parameterization == "linear":
        from .r4_cylinder_branch import station_jet
        from .r4_trim_membership import _linear, _local_point

        point, first, second = station_jet(engine, curve, parameter, order=2)
        return (_local_point(trim, point),
                *(tuple(_linear(vector, basis) for basis in trim.frame) for vector in (first, second)))
    if type(curve) is CylinderIntersectionCurve:
        from .r4_fold_station import FOLD_PARAMETERIZATIONS, fold_station_jet
        from .r4_trim_membership import _linear, _local_point

        if curve.parameterization in FOLD_PARAMETERIZATIONS:
            point, first, second = fold_station_jet(engine, curve, parameter, order=2)
            return (_local_point(trim, point),
                    *(tuple(_linear(vector, basis) for basis in trim.frame) for vector in (first, second)))
    from .branch_curves import BezierQuadricCurve
    from .quadric_curves import QuadricIntersectionCurve
    if type(curve) in (BezierQuadricCurve, QuadricIntersectionCurve):
        from .r4_branch_station import branch_jet
        from .r4_quadric_station import station_from_definition
        from .r4_trim_membership import _linear, _local_point

        if type(curve) is QuadricIntersectionCurve:
            point, first, second = station_from_definition(engine, curve, parameter, second_order=True)
        else:
            point, first, second = branch_jet(engine, curve, parameter)
        return (_local_point(trim, point),
                *(tuple(_linear(vector, basis) for basis in trim.frame) for vector in (first, second)))
    ordering.refuse("station_curve", f"unbound cylinder ordering station type {type(curve).__name__}")


def _sign(box):
    if box.lo > 0:
        return 1
    if box.hi < 0:
        return -1
    if box.lo == box.hi == 0:
        return 0
    raise _BudgetExhausted()


def _half(ray, cut=None):
    if cut is not None:
        # Rotate into the frame of the junction's cut direction (exact rationals).
        ray = (_add(_scale(ray[0], cut[0]), _scale(ray[1], cut[1])),
               _sub(_scale(ray[1], cut[0]), _scale(ray[0], cut[1])))
    vertical = _sign(ray[1])
    if vertical:
        return 0 if vertical > 0 else 1
    horizontal = _sign(ray[0])
    if not horizontal:
        raise _BudgetExhausted()
    return 0 if horizontal > 0 else 1


def _curvature_key(direction, acceleration):
    signed_cross = _det(direction, acceleration)
    sign = _sign(signed_cross)
    if not sign:
        return _ZERO
    length_squared = _add(_square(direction[0]), _square(direction[1]))
    length_sixth = Box(length_squared.lo**3, length_squared.hi**3)
    return _scale(_divide(_square(signed_cross), length_sixth), sign)


def compare_endpoints(first, second, cut=None):
    """Compare outgoing rays, using signed curvature only for a proved ray tie.

    The linear order starts at the chart's +x direction unless ``cut`` (an
    exact direction, the same for every comparison at one junction) is given;
    either way the cyclic order is the same.
    """
    for level in range(L_MAX + 1):
        engine = Canonical(level)
        try:
            first_ray, first_acceleration = first.jet(engine)
            second_ray, second_acceleration = second.jet(engine)
            first_half, second_half = _half(first_ray, cut), _half(second_ray, cut)
            if first_half != second_half:
                return -1 if first_half < second_half else 1
            orientation = _sign(_det(first_ray, second_ray))
            if orientation:
                return -orientation
            order = _sign(_sub(_curvature_key(first_ray, first_acceleration),
                               _curvature_key(second_ray, second_acceleration)))
            if order:
                record_trim_coverage("decision:curvature_tie_separated")
                return order
        except _BudgetExhausted:
            continue
    first.ordering.refuse("outgoing_order", "tangent or signed curvature tie is not separable")


def junction_cut(endpoints):
    """An exact cut direction in the widest angular gap between a junction's rays.

    Used only after the +x cut could not place a ray. The rounded angles
    only choose the cut; every half-plane and orientation decision made with
    it is still certified by ``compare_endpoints``. Returns None if a ray
    has no enclosure.
    """
    angles = []
    for endpoint in endpoints:
        for level in range(L_MAX + 1):
            try:
                ray, _ = endpoint.jet(Canonical(level))
            except _BudgetExhausted:
                continue
            try:
                angles.append(math.atan2(float((ray[1].lo+ray[1].hi)/2), float((ray[0].lo+ray[0].hi)/2)))
            except (OverflowError, ValueError):
                return None
            break
        else:
            return None
    angles.sort()
    gaps = [(b - a, a) for a, b in zip(angles, angles[1:])] + [(angles[0] + math.tau - angles[-1], angles[-1])]
    width, low = max(gaps)
    middle = low + width/2
    return F(math.cos(middle)), F(math.sin(middle))


def order_outgoing(ordering, outgoing, check):
    """Validate projected junction identity and sort for the normal cycle walk."""
    owners = {}
    for vertex, entries in enumerate(outgoing):
        if not entries:
            continue
        station = entries[0][0].projected_key()
        for endpoint, _, _, _ in entries:
            check()
            key = endpoint.projected_key()
            if owners.setdefault(key, vertex) != vertex:
                ordering.refuse("junction_incidence", "one projected station has distinct vertex identities")
            if key != station:
                ordering.refuse("junction_incidence", "a rounded cluster combines distinct projected stations")

        def compare(first, second):
            check()
            return compare_endpoints(first[0], second[0])

        entries.sort(key=cmp_to_key(compare))
        record_trim_coverage("decision:ordered_cylinder_vertex")
