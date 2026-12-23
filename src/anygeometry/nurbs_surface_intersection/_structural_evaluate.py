"""Canonical-once evaluation of exact structural scalar intersections."""
import dataclasses
import time

from ..errors import GeometryError
from ..tolerance import TolerancePolicy
from ._evaluate import ArcEvaluation, PointPublication, RefinementLevels, _RootCopy, _grid, _enclose_dependent
from ._bernstein import derivative_grid
from ._intervals import Interval, diameter_upper, exact_parameter
from ._topology import Enclosures, world_box
from ._source import (IntersectionResult, IntersectionStatus, SourceDefinition, Limits, isolate_callback,
    NurbsSurfaceIntersectionIntegrityError, NurbsSurfaceIntersectionCancelled, NurbsSurfaceIntersectionRefused)

ALGORITHMS = ("shared-affine-projection-scalar", "shared-separable-rational-projection-scalar")


def evaluate_structural_batch(result, requests, *, first, second, tolerances,
                              qualification=None, cancellation_check=None):
    from .query import query_nurbs_surface_intersection
    from ._dependencies import verify_dependencies
    verify_dependencies()
    started = time.perf_counter()
    if not isinstance(tolerances, TolerancePolicy):
        raise GeometryError("tolerances must be a TolerancePolicy")
    if cancellation_check is not None and not callable(cancellation_check):
        raise GeometryError("cancellation_check must be callable")
    if (type(result) is not IntersectionResult or type(result.first_source) is not SourceDefinition
            or type(result.second_source) is not SourceDefinition):
        raise NurbsSurfaceIntersectionIntegrityError("structural evaluation requires canonical result/source types")
    source_a,source_b = SourceDefinition.capture(first),SourceDefinition.capture(second)
    if result.first_source != source_a or result.second_source != source_b:
        raise NurbsSurfaceIntersectionIntegrityError("structural result differs from actual source definitions")
    supplied = (result.status,result.algorithm,result.structural,result.roots,result.boxes,
                result.components,result.descriptor_digest)
    tolerances = TolerancePolicy(**{f.name:getattr(tolerances,f.name) for f in dataclasses.fields(tolerances)})
    limits = Limits.read(qualification)
    callback = isolate_callback(cancellation_check)
    def live():
        if not source_a.matches(first) or not source_b.matches(second):
            raise NurbsSurfaceIntersectionIntegrityError("an input surface differs from the captured structural source")
    def tick():
        if callback is not None and callback():
            raise NurbsSurfaceIntersectionCancelled("structural arc evaluation cancelled")
        live()
    tick()
    canonical = query_nurbs_surface_intersection(first,second,tolerances=tolerances,
                                               qualification=limits,cancellation_check=tick)
    trusted = (canonical.status,canonical.algorithm,canonical.structural,canonical.roots,canonical.boxes,
               canonical.components,canonical.descriptor_digest)
    if (canonical.status is not IntersectionStatus.CERTIFIED or canonical.algorithm not in ALGORITHMS
            or supplied != trusted):
        raise NurbsSurfaceIntersectionIntegrityError("structural descriptors differ from the canonical re-derivation")
    # No caller result/source/descriptor reads beyond this comparison. Iterator
    # and callback mutation cannot replace any invocation-local proof authority.
    from ._evaluate import require_parameters
    return require_parameters(_evaluate_validated_structural(canonical,requests,tolerances=tolerances,limits=limits,
        tick=tick,live=live,started=started,source_a=source_a,source_b=source_b))


def _evaluate_validated_structural(canonical, requests, *, tolerances, limits, tick, live, started, source_a, source_b,
                                   box_only=False, first_boxes=None):
    """Internal invocation-local continuation; canonical must be freshly rederived.

    The list ``first_boxes`` receives for each point the record that ``box_only`` would give.
    """
    roots,boxes,components = canonical.roots,canonical.boxes,canonical.components
    validation_seconds = time.perf_counter()-started
    surface_a,surface_b = source_a.rebuild(),source_b.rebuild()
    enclosures = Enclosures(surface_a,surface_b)
    cap = 4*limits.max_newton_iterations
    levels = RefinementLevels(lambda index:_RootCopy(roots[index]),_RootCopy.refined)
    publication = PointPublication(tuple((s,s.exact_net()) for s in (surface_a,surface_b)),tolerances,box_only)
    def evaluate_one(component_index,arc_index,station):
        try:
            station = exact_parameter(station)
        except (TypeError, ValueError, OverflowError) as error:
            raise GeometryError("station must be a finite real number") from error
        if not 0 <= station <= 1:
            raise GeometryError("station must lie in [0,1]")
        try:
            arc = components[component_index].arcs[arc_index]
            if component_index < 0 or arc_index < 0:
                raise IndexError
        except (IndexError, TypeError) as error:
            raise GeometryError("no such component or arc") from error
        box = boxes[arc.box_index]
        steps = 0
        publication.begin()
        if station in (0, 1):
            ident = arc.first_root if station == 0 else arc.second_root
            while True:
                root = levels.at(ident, steps)
                native = root.native()
                charts, low, high = world_box(enclosures, native)
                if publication.offer(native, charts, low, high, steps) or steps >= cap or root.exact:
                    message = "endpoint enclosure cannot reach the length/residual target (work or representability)"
                    break
                tick()
                steps += 1
        else:
            slicing = arc.slicing_axis
            grid = _grid(box)
            d_grid = derivative_grid(grid, 1)
            s_range, x_range = (box.u_range, box.v_range) if box.kind == "v" else (box.v_range, box.u_range)
            previous = None
            message = ("the point enclosure cannot reach the length/residual target within the work bound "
                       "(or the station is too close to an endpoint to separate)")
            while True:
                copies = (levels.at(arc.first_root, steps), levels.at(arc.second_root, steps))
                ia, ib = (c.projection(slicing) for c in copies)
                s_int = ia.scale(1 - station) + ib.scale(station)          # actual endpoints, interval arithmetic
                lo, hi = max(s_int.lo, s_range[0]), min(s_int.hi, s_range[1])
                native = None
                if lo <= hi:
                    width = s_range[1] - s_range[0]
                    sigma = Interval((lo - s_range[0]) / width, (hi - s_range[0]) / width)
                    x = _enclose_dependent(grid, d_grid, sigma)
                    if x is not None:
                        x_lo = x_range[0] + x.lo * (x_range[1] - x_range[0])
                        x_hi = x_range[0] + x.hi * (x_range[1] - x_range[0])
                        native = ((lo, hi), (x_lo, x_hi)) if box.kind == "v" else ((x_lo, x_hi), (lo, hi))
                        charts, low, high = world_box(enclosures, native)
                        if publication.offer(native, charts, low, high, steps):
                            break
                state = (native, copies[0].lo, copies[0].hi, copies[1].lo, copies[1].hi)
                if steps >= cap or state == previous:
                    break
                previous = state
                tick()
                steps += 1
        payload = publication.result(message)
        live()
        tick()                                  # the tail ends with a callback boundary (cancel, then live check)
        live()                                  # also without a callback; nothing below calls user code
        def record(payload):
            native, charts, low, high, witness, parameters, squared, steps = payload
            return ArcEvaluation(component_index, arc_index, station, native, charts[0], charts[1], low, high, witness,
                                 False, diameter_upper(squared), publication.target, steps, validation_seconds,
                                 time.perf_counter() - started, *parameters)
        if first_boxes is not None:
            first_boxes.append(record(publication.box))
        return record(payload)
    output=[]
    for request in requests:
        tick()
        if len(output) >= limits.max_trace_segments:
            raise NurbsSurfaceIntersectionRefused("evaluation batch point limit exhausted")
        output.append(evaluate_one(*request))
    tick()
    live()
    return tuple(output)
