"""Geometry-owner charts for analytic Plane and Cylinder material domains.

Trim loops are exact curve definitions. Evaluation samples describe the support;
material membership is a separate analytic trim predicate, never a sampled
polygon certificate. A chart collection binds the complete source document.
"""
from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID
from weakref import WeakKeyDictionary
import numpy as np

from .arrangement_geometry import LinePath, point_parameters
from .errors import GeometryError
from .exact_predicates import exact, exact_dot
from .identity import EntityHandle
from .line_ranges import LineRange
from .material_arrangement import MaterialDomain, arrange_material
from .member_arrangements import _support_roots
from .planar_exact import ExactPlane
from .serialization import _decision_document as to_dict, _serialized_model_state, _qualified_model_state
from .surfaces import Plane, Cylinder
from .support_curves import PlaneNurbsCurve
from .definition_binding import definition_checksum

# Reuse completed qualification only while both immutable evidence and the
# complete live document retain their content bindings. The cache is external
# to model state. A current-source epoch retains one signature per live
# singleton face plus eight recent other collections. This bounds memory by
# the current live model scope rather than evicting alternating face proofs;
# evicted collections are fully validated, never refused. Changed evidence and
# direct document edits still require full validation.
_validated_collections = WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class TrimmedSurfaceChart:
    face: EntityHandle
    face_uses: tuple[EntityHandle, ...]
    domain: MaterialDomain
    world_tolerance: float
    material_area: float

    @property
    def support(self):
        return self.domain.support

    @property
    def boundaries(self):
        return self.domain.boundaries

    @property
    def face_use(self):
        if len(self.face_uses) != 1:
            raise GeometryError("chart has no unique FaceUse; select an explicit structural occurrence")
        return self.face_uses[0]


@dataclass(frozen=True, slots=True)
class TrimmedSurfaceCharts:
    model_id: UUID
    revision: int
    source_checksum: str
    charts: tuple[TrimmedSurfaceChart, ...]


@dataclass(frozen=True, slots=True)
class TrimmedSurfaceChartQueryResult:
    """One face's qualified charts or its original GeometryError message."""
    face: EntityHandle
    charts: TrimmedSurfaceCharts | None
    error: str | None


@dataclass(frozen=True, slots=True)
class TrimmedSurfaceChartQueryResults:
    model_id: UUID
    revision: int
    source_checksum: str
    results: tuple[TrimmedSurfaceChartQueryResult, ...]


class _ChartQueryCancelled(GeometryError):
    pass


def _check(callback, phase):
    if callback is not None and callback(phase):
        raise _ChartQueryCancelled("trimmed surface chart query cancelled")


def _handle(model, handle):
    if not isinstance(handle,EntityHandle):
        raise GeometryError("trimmed charts require model-bound handles")
    if handle.model_id != model.model_id:
        raise GeometryError("trimmed chart handle belongs to another model")
    model.handle(handle.kind,handle.id)


def _selected_faces(model, operands):
    faces = set()
    for operand in (tuple(model.faces) if operands is None else operands):
        handle = model.handle("face", operand) if isinstance(operand, int) else operand
        _handle(model,handle)
        if handle.kind == "face":
            faces.add(handle.id)
        elif handle.kind == "face_use":
            faces.add(model.face_uses[handle.id].face_id)
        elif handle.kind == "sheet":
            faces.update(model.face_uses[identifier].face_id
                         for identifier in model.sheets[handle.id].face_use_ids)
        else:
            raise GeometryError("trimmed charts require faces, FaceUses or Sheets")
    return tuple(sorted(faces))


def _arranged_material_area(domain, tolerance, area_tolerance, cancellation_check, *, claimed=None):
    arrangement = arrange_material(
        domain, (), tolerance=tolerance, area_tolerance=area_tolerance,
        cancellation_check=lambda: (_check(cancellation_check, "trim arrangement") or False),
    )
    trim = domain._r4_trim_certificate() if type(domain.support) is Cylinder else None
    if trim is not None:
        from .r4_cylinder_ordering import authored_world_area

        return authored_world_area(
            trim, area_tolerance, lambda: _check(cancellation_check, "trim physical area"), claimed=claimed
        )
    return domain.material_world_area(arrangement)


def _on_plane(curve, plane, tolerance):
    """Whether both exact ends of a retained piece of a straight line, and so all of it, lie within the tolerance."""
    chart = ExactPlane.from_plane(plane)
    limit2 = exact(tolerance)**2*exact_dot(chart.normal, chart.normal)
    return all((exact_dot(chart.normal, curve.exact_point(t))-chart.offset())**2 <= limit2 for t in (0, 1))


def _qualified_chart(model, face_id, cancellation_check, *, source_tensors=False):
    _check(cancellation_check, "trimmed surface chart qualification")
    from .source_tensor_chart import source_tensor_chart
    view = source_tensor_chart(model, face_id) if source_tensors else None
    domain = MaterialDomain.from_model(view if view is not None else model, face_id)
    boxes = [path.curve.bounds() for loop in domain.boundaries for path in loop]
    length = float(np.linalg.norm(np.max([box[1] for box in boxes],axis=0)
                                  - np.min([box[0] for box in boxes],axis=0)))
    tolerance = model.tolerance.effective_length(length)
    trim = domain._r4_trim_certificate(require_cylinder=True) if type(domain.support) is Cylinder else None
    if trim is not None and all(
        sector.boundary_error <= exact(tolerance) for sector in (trim, *trim.holes)
    ):
        _check(cancellation_check, "trim support predicate")
    else:
        for loop in domain.boundaries:
            for path in loop:
                if type(path.curve) is LineRange and isinstance(domain.support, Plane):
                    _check(cancellation_check, "trim support predicate")
                    if _on_plane(path.curve, domain.support, tolerance):
                        continue
                    raise GeometryError(f"face {face_id} trim is not contained in its analytic support")
                roots = _support_roots(path.curve, domain.support, tolerance,
                    lambda: _check(cancellation_check, "trim support predicate"), certify_roots=False)
                if roots is not None:
                    raise GeometryError(f"face {face_id} trim is not contained in its analytic support")
    from .nurbs import NurbsSurface
    if isinstance(domain.support, NurbsSurface):
        # NURBS material is established by the owner's chart predicates, not
        # by the generic proximity-based analytic arrangement. This is trim
        # authority only; metric/whole-cell source maps remain separate.
        if view is None:
            problems = model._validate_face_geometry(face_id)
        else:
            from .model import GeometryModel
            face = view.faces[face_id]
            loops = (face.loop, *face.holes)
            GeometryModel._require_nurbs_face_loops(view, view.support, loops)
            problems = GeometryModel._validate_nurbs_trims(view, face_id, view.support, loops)
        if problems:
            raise GeometryError('; '.join(problems))
        area_tolerance = model.tolerance.effective_area(length)
        material_area = abs(domain.world_area_loop(domain.boundaries[0], area_tolerance)) - sum(
            abs(domain.world_area_loop(loop, area_tolerance)) for loop in domain.boundaries[1:])
        if not np.isfinite(material_area) or material_area <= 0:
            raise GeometryError('NURBS material area estimate is not positive and finite')
    elif isinstance(domain.support, Plane) and any(
            isinstance(path.curve, PlaneNurbsCurve)
            for loop in domain.boundaries for path in loop):
        problems = model._validate_face_geometry(face_id)
        if problems:
            raise GeometryError('; '.join(problems))
        # The fresh face proof above uses bounded Green intervals for
        # orientation/coverage. Their loose midpoint is NOT an accurate area
        # estimate. Preserve the established metadata estimator and precisely
        # the same tolerance expression used by collection binding below.
        area_tolerance = model.tolerance.effective_area(length)
        native_tolerance = area_tolerance/domain.area_jacobian
        material_area = domain.original_world_area(native_tolerance*.05*domain.area_jacobian)
        if not np.isfinite(material_area) or material_area <= 0:
            raise GeometryError('plane implicit material area estimate is not positive')
    else:
        material_area = _arranged_material_area(
            domain, tolerance, model.tolerance.effective_area(length), cancellation_check
        )
    return TrimmedSurfaceChart(model.handle("face",face_id), tuple(
        model.handle("face_use",identifier) for identifier,use in sorted(model.face_uses.items())
        if use.face_id == face_id), domain, tolerance, material_area)


def _query_start(model, expected_revision, cancellation_check):
    revision = model.revision
    if expected_revision is not None and expected_revision != revision:
        raise GeometryError("trimmed surface chart query revision is stale")
    checksum = _qualified_model_state(model)["checksum"]["value"]
    _check(cancellation_check, "trimmed surface chart query")
    return revision, checksum


def _query_end(model, revision, checksum, cancellation_check):
    _check(cancellation_check, "trimmed surface chart query complete")
    if model.revision != revision:
        raise GeometryError("geometry changed during trimmed chart query")
    _qualified_model_state(model, expected_checksum=checksum,
                           changed_message="geometry changed during trimmed chart query")


def query_trimmed_surface_charts(model, operands=None, *, expected_revision=None,
                                cancellation_check=None, source_tensors=False):
    """Return all selected material charts, including every hole and trim.

    Faces, FaceUses and Sheets are accepted; omitted operands select all faces.
    Plane charts use their stored affine basis. Cylinder charts use the native
    angular/axial basis, with the original face boundaries retaining seam sides.
    There is no face, hole or intersection count limit.
    """
    revision, checksum = _query_start(model, expected_revision, cancellation_check)
    charts = tuple(_qualified_chart(model, face_id, cancellation_check, source_tensors=source_tensors)
                   for face_id in _selected_faces(model, operands))
    _query_end(model, revision, checksum, cancellation_check)
    return TrimmedSurfaceCharts(model.model_id,revision,checksum,tuple(charts))


def query_trimmed_surface_charts_by_face(model, operands=None, *, expected_revision=None,
                                        cancellation_check=None):
    """Batch the same qualifications, retaining one result/error per face.

    Results are sorted by face ID; Sheets and FaceUses expand exactly as in the
    all-or-error query. Source/selection errors, cancellation and concurrent raw
    mutation abort the entire query. A successful row is a normal bound
    ``TrimmedSurfaceCharts`` collection and uses its existing public validator.
    """
    revision, checksum = _query_start(model, expected_revision, cancellation_check)
    results = []
    for face_id in _selected_faces(model, operands):
        _check(cancellation_check, "trimmed surface chart qualification")
        try:
            chart = _qualified_chart(model, face_id, cancellation_check)
        except _ChartQueryCancelled:
            raise
        except GeometryError as error:
            results.append(TrimmedSurfaceChartQueryResult(model.handle("face", face_id), None, str(error)))
        else:
            results.append(TrimmedSurfaceChartQueryResult(chart.face,
                TrimmedSurfaceCharts(model.model_id, revision, checksum, (chart,)), None))
    _query_end(model, revision, checksum, cancellation_check)
    return TrimmedSurfaceChartQueryResults(model.model_id, revision, checksum, tuple(results))


def validate_trimmed_surface_charts_binding(model, result, *, expected_revision=None,
                                            cancellation_check=None):
    if not isinstance(result, TrimmedSurfaceCharts):
        raise TypeError("trimmed chart binding needs a TrimmedSurfaceCharts result")
    from ._material_validation_cache import (guarded_callback, validation_epoch, singleton_face,
                                             contains, remember, validate_evidence_native)
    cancellation_check = guarded_callback(model, result, cancellation_check, result.source_checksum)
    _check(cancellation_check, "trimmed surface chart binding")
    if result.model_id != model.model_id:
        raise GeometryError("trimmed chart binding belongs to another model")
    if result.revision != model.revision or (expected_revision is not None
                                            and expected_revision != model.revision):
        raise GeometryError("trimmed chart binding is stale")
    _qualified_model_state(model, expected_checksum=result.source_checksum,
                           changed_message="trimmed chart source binding changed")
    signature=(result.source_checksum,definition_checksum(result))
    epoch = validation_epoch(model, result.source_checksum)
    if not validate_evidence_native(result):
        epoch = None
    scope = singleton_face(model, result)
    if contains(_validated_collections, model, epoch, scope, signature):
        return
    # A changed evidence collection must receive full source qualification.
    to_dict(model)
    for chart in result.charts:
        _handle(model,chart.face)
        if chart.face.kind != 'face':
            raise GeometryError("trimmed chart binding requires a face")
        from .nurbs import NurbsSurface
        from .source_tensor_chart import source_tensor_chart
        view = source_tensor_chart(model, chart.face.id) if type(chart.support) is NurbsSurface else None
        live = MaterialDomain.from_model(view if view is not None else model, chart.face.id)
        if definition_checksum(live) != definition_checksum(chart.domain):
            raise GeometryError("trimmed chart analytic definition binding changed")
        uses = tuple(model.handle('face_use',identifier) for identifier,use in sorted(model.face_uses.items())
                     if use.face_id==chart.face.id)
        if chart.face_uses != uses:
            raise GeometryError("trimmed chart occurrence binding changed")
        boxes=[path.curve.bounds() for loop in live.boundaries for path in loop]
        length=float(np.linalg.norm(np.max([box[1] for box in boxes],axis=0)
                                    -np.min([box[0] for box in boxes],axis=0)))
        if chart.world_tolerance != model.tolerance.effective_length(length):
            raise GeometryError("trimmed chart tolerance binding changed")
        area_tolerance=model.tolerance.effective_area(length)
        if type(live.support) is Cylinder and live._r4_trim_certificate(require_cylinder=True) is not None:
            area = _arranged_material_area(
                live, chart.world_tolerance, area_tolerance, cancellation_check, claimed=chart.material_area
            )
        else:
            native_tolerance=area_tolerance/live.area_jacobian
            area=live.original_world_area(native_tolerance*.05*live.area_jacobian)
        if area is None or not np.isfinite(chart.material_area) or abs(area-chart.material_area)>area_tolerance:
            raise GeometryError("trimmed chart material area binding changed")
        for use in chart.face_uses:
            _handle(model,use)
            if model.face_uses[use.id].face_id != chart.face.id:
                raise GeometryError("trimmed chart FaceUse binding changed")
    _check(cancellation_check,"trimmed surface chart validation complete")
    if model.revision != result.revision:
        raise GeometryError("trimmed chart source binding changed during validation")
    _qualified_model_state(model, expected_checksum=result.source_checksum,
                           changed_message="trimmed chart source binding changed during validation")
    final_epoch = validation_epoch(model, result.source_checksum)
    validate_evidence_native(result)
    if (epoch is not None and final_epoch != epoch) or definition_checksum(result) != signature[1]:
        raise GeometryError('trimmed chart native or evidence binding changed during validation')
    remember(_validated_collections, model, epoch, scope, signature)


def _rows(parameters):
    try:
        values=np.asarray(parameters,dtype=float)
    except (TypeError,ValueError) as error:
        raise GeometryError("trimmed chart parameters must be finite (..., 2) arrays") from error
    if values.ndim < 1 or values.shape[-1] != 2 or not np.all(np.isfinite(values)):
        raise GeometryError("trimmed chart parameters must be finite (..., 2) arrays")
    return values, values.reshape(-1,2)


def evaluate_trimmed_surface_chart(model,result,face,parameters,*,require_material=False,
                                   cancellation_check=None):
    """Evaluate a bound support in batches, optionally rejecting void samples.

    With require_material=False this also evaluates the support extension used
    by metric and projection algorithms. It does not assert material coverage.
    """
    validate_trimmed_surface_charts_binding(model,result,cancellation_check=cancellation_check)
    identifier=face if isinstance(face,int) else face.id
    if not isinstance(face,int):
        _handle(model,face)
        if face.kind != "face":
            raise GeometryError("trimmed chart evaluation requires a face")
    chart=next((chart for chart in result.charts if chart.face.id==identifier),None)
    if chart is None:
        raise GeometryError("face is not selected by the trimmed chart binding")
    values,rows=_rows(parameters)
    trim = None
    if require_material and type(chart.support) is Cylinder:
        trim = chart.domain._r4_trim_certificate()
    if trim is not None:
        from .r4_cone_trim import native_chart_contains

        for row in rows:
            _check(cancellation_check, "trim chart material evaluation")
            if not native_chart_contains(trim, row, chart.world_tolerance):
                raise GeometryError("trimmed chart sample is outside material")

    positions=np.asarray([chart.support.evaluate(*uv) for uv in rows],dtype=float).reshape((-1,3))
    if require_material and trim is None:
        for point in positions:
            boundary=any(point_parameters(path.curve,point,tolerance=chart.world_tolerance)
                         for loop in chart.boundaries for path in loop)
            if not boundary and not chart.domain.contains(LinePath(tuple(point),tuple(point)),0.,chart.world_tolerance):
                raise GeometryError("trimmed chart sample is outside material")
    if not np.all(np.isfinite(positions)):
        raise GeometryError("trimmed chart evaluation produced nonfinite results")
    validate_trimmed_surface_charts_binding(model,result,cancellation_check=cancellation_check)
    return positions.reshape((*values.shape[:-1],3)).copy()
