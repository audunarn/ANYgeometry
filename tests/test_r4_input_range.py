"""R4 supported input range (owner decisions 46, 50, 70, 75): outside it, a typed refusal at entry."""
from math import inf, nextafter, pi, tau

import numpy as np
import pytest

from anygeometry import Cone, Cylinder, r4_cone_trim, r4_query_trim, r4_trim_membership
from anygeometry.arrangement_geometry import LinePath
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
from anygeometry.r4_angular_loop import AngularLoop, certified_left_probe, left_probe
from anygeometry.r4_default_ordering import StoredChart
from anygeometry.r4_trim_membership import TrimMembershipRefusal, certificate_for, experimental_trim_membership
from anygeometry.tolerance import TolerancePolicy
from test_r4_trim_membership import _sector

TOLERANCE = 2.0**-30


def _opt_ins():
    """Every opt-in: with any of them on, the B2 small-coordinate floor stands, as on main (owner decision 150)."""
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
    return (experimental_trim_membership, experimental_angular_patch, experimental_sector_endpoint_incidence)


def require_supported_range(*args):
    r4_trim_membership.require_supported_range(*args)


def _cylinder(radius=1.0, height=1.0, start=0.0, sweep=1.0, origin=(0, 0, 0)):
    return Cylinder(origin, (0, 0, 1), (1, 0, 0), radius, height, start, sweep)


def _cone(first, second, height=1.0):
    return Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), first, second, height, 0.0, 1.0)


def _tampered(name, value):
    support = _cylinder()
    object.__setattr__(support, name, value)
    return support


def _refused(bound, support, tolerance=TOLERANCE, positions=()):
    with pytest.raises(TrimMembershipRefusal) as caught:
        require_supported_range(7, support, tolerance, positions)
    assert (caught.value.face_id, caught.value.predicate, caught.value.reason) == (7, "input_range", bound)


@pytest.mark.parametrize("name, value", [
    ("radius", np.float32(1)), ("height", True), ("start_angle", np.float16(0)), ("sweep_angle", 1),
    ("radius", np.longdouble(1)), ("origin", np.zeros(3, np.float32)), ("axis", np.zeros(4)),
    ("origin", np.zeros(3, ">f8")), ("radial_direction", (1.0, 0.0, 0.0)),
])
def test_b1_only_binary64_storage_is_supported(name, value):
    _refused("B1", _tampered(name, value))


def test_b1_compares_types_by_identity():
    class Meta(type):
        def __eq__(self, other):
            return True

        __hash__ = type.__hash__

    class Hostile(np.ndarray, metaclass=Meta):
        pass

    _refused("B1", _tampered("origin", np.zeros(3).view(Hostile)))
    require_supported_range(7, _tampered("radius", np.float64(1)), np.float64(TOLERANCE))


@pytest.mark.parametrize("support, tolerance", [
    (_cylinder(radius=2.0**112), 2.0**64), (_cylinder(radius=2.0**-1074), TOLERANCE),
    (_cylinder(height=-2.0**65), 2.0**64), (_cylinder(start=inf), TOLERANCE),
    (_cylinder(start=float("nan")), TOLERANCE), (_cylinder(origin=(2.0**-65, 0, 0)), TOLERANCE),
    (_cylinder(), 2.0**-65), (_cylinder(), inf),
])
def test_b2_magnitudes(support, tolerance):
    if tuple(map(float, support.origin)) == (2.0**-65, 0.0, 0.0):
        # Owner decision 150 (2026-12-17): with every opt-in off a coordinate below 2^-64 is rounding residue of a zero
        # and is accepted; with an opt-in on the B2 floor stands, as on main.
        require_supported_range(7, support, tolerance, ())
        for opt_in in _opt_ins():
            with opt_in():
                _refused("B2", support, tolerance)
        return
    _refused("B2", support, tolerance)


def test_b2_vertex_coordinates():
    _refused("B2", _cylinder(), positions=(np.asarray((0.0, 2.0**65, 0.0)),))
    _refused("B2", _cylinder(), positions=(np.asarray((0.0, float("nan"), 0.0)),))


def test_b6_sweep_is_at_most_one_turn():
    require_supported_range(7, _cylinder(sweep=-tau), TOLERANCE)
    _refused("B6", _cylinder(sweep=nextafter(tau, inf)))
    _refused("B6", _cylinder(sweep=3*pi), None)


def test_b5_start_angle():
    require_supported_range(7, _cylinder(start=-64.0), TOLERANCE)
    _refused("B5", _cylinder(start=nextafter(64.0, inf)))
    _refused("B5", _cylinder(start=-2.0**104), None)


def test_b3_extent_against_the_tolerance():
    require_supported_range(7, _cylinder(radius=2.0**22), TOLERANCE)
    _refused("B3", _cylinder(radius=nextafter(2.0**22, inf)))
    _refused("B3", _cylinder(origin=(-2.0**23, 0, 0)))
    _refused("B3", _cylinder(), positions=(np.asarray((0.0, 0.0, 2.0**23)),))


def test_b4_radius_and_height_floor_is_eight_tolerances():
    floor = 8*TOLERANCE
    below = nextafter(floor, 0.0)
    require_supported_range(7, _cylinder(radius=floor, height=-floor), TOLERANCE)
    _refused("B4", _cylinder(radius=below))
    _refused("B4", _cylinder(height=below))
    require_supported_range(7, _cone(0.0, floor), TOLERANCE)       # apex radius 0 stays allowed
    require_supported_range(7, _cone(below, 1.0), TOLERANCE)       # the larger end radius counts
    _refused("B4", _cone(0.0, below))


def test_a_chart_without_a_tolerance_checks_the_tolerance_free_bounds_only():
    require_supported_range(7, _cylinder(radius=2.0**-40))


def _coarse(length):
    return TolerancePolicy(length=length, relative_length=2.0**-72)


@pytest.mark.parametrize("length, bound", [(2.0**-60, "B3"), (nextafter(0.25, 1.0), "B4")])
def test_model_certificate_refuses_at_entry(length, bound):
    model, face = _sector()
    assert certificate_for(model, face) is not None
    model.set_document_settings(tolerance=_coarse(length))
    with pytest.raises(TrimMembershipRefusal, match=f"input_range: {bound}"):
        certificate_for(model, face)


def test_model_certificate_accepts_the_floor_itself():
    model, face = _sector()
    model.set_document_settings(tolerance=_coarse(0.25))       # height 2 = 8 tolerances
    certificate_for(model, face)


@pytest.mark.parametrize("direct", [False, True])
def test_cone_certificate_refuses_at_entry_on_both_routes(direct):
    from test_r4_cone_trim import frustum

    model, face = frustum()
    model.set_document_settings(tolerance=_coarse(2.0**-60))
    surface = model.faces[face].surface
    with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
        if direct:
            r4_cone_trim.model_certificate(model, face, surface)
        else:
            certificate_for(model, face)


@pytest.mark.parametrize("enabled", [False, True])
def test_no_fallback_route_answers_for_an_unsupported_input(enabled):
    """A refusal at entry is not an exclusion: the default routes must not classify the face another way."""
    from contextlib import nullcontext

    model, face = _sector()
    model.set_document_settings(tolerance=_coarse(2.0**-60))
    context = experimental_trim_membership if enabled else nullcontext
    with context():
        with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
            model.face_contains_uv(face, (0.5, 0.5))
        with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
            MaterialDomain.from_model(model, face)
        with pytest.raises(TrimMembershipRefusal, match="query_trim: input_range: B3"):
            r4_query_trim.QueryTrim(model, face).state((4.0, 3.0, 1.0), 2.0**-60)


def _chart(support):
    curve = LinePath((1, 0, 0), (1, 0, 1))
    return StoredChart.bind(7, support), curve


def test_standalone_loop_entry():
    chart, curve = _chart(_cylinder(start=65.0))
    with pytest.raises(TrimMembershipRefusal, match="input_range: B5"):
        AngularLoop.bind(chart, (ArrangementPath(curve), ArrangementPath(curve.subcurve(1, 0))))


@pytest.mark.parametrize("support, bound", [(_cylinder(start=65.0), "B5"), (_cylinder(radius=2.0**-40), "B4")])
def test_standalone_probe_entries(support, bound):
    chart, curve = _chart(support)
    with pytest.raises(TrimMembershipRefusal, match=f"input_range: {bound}"):
        left_probe(chart, curve, TOLERANCE)
    with pytest.raises(TrimMembershipRefusal, match=f"input_range: {bound}"):
        certified_left_probe(chart, curve, [], None, TOLERANCE, lambda probe: probe)


def test_coalesced_views_carry_the_model_tolerance():
    from anygeometry.interior_edges import _coalesced_trim

    model, face = _sector()
    middle, = model.add_points([(0, 5, 1)])
    # Split one ruling, so the certificate is proved on a view of the model.
    source = model.faces[face]
    end = source.loop[1]
    edge = model.edges[end.edge]
    first, second = model.add_line(edge.start, middle), model.add_line(middle, edge.end)
    from dataclasses import replace

    from anygeometry.entities import OrientedEdge

    split = replace(source, loop=(source.loop[0], OrientedEdge(first, True), OrientedEdge(second, True),
                                  *source.loop[2:]))
    assert _coalesced_trim(model, split) is not None
    model.set_document_settings(tolerance=_coarse(2.0**-60))
    with pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
        _coalesced_trim(model, split)


@pytest.mark.parametrize("projection", [False, True])
def test_a_stored_full_turn_support_is_checked_on_the_default_route(projection):
    """Codex r1 H1: a full-turn support has no partial-chart binding, so the material domain checks it."""
    model, face = _sector()
    surface = model.faces[face].surface
    object.__setattr__(surface, "sweep_angle", tau)
    model.set_document_settings(tolerance=_coarse(0.75))       # height 2 < 8 tolerances
    with pytest.raises(TrimMembershipRefusal, match="input_range: B4"):
        if projection:
            model.project_to_face(face, (4.0, 3.0, 1.0))
        else:
            MaterialDomain.from_model(model, face)


def test_spline_control_vertices_are_boundary_coordinates():
    """Codex r1 M1."""
    model, face = _sector()
    start, control, end = model.add_points([(0, 5, -8), (0, 5, 2.0**-65), (0, 5, 8)])
    spline = model.add_spline(start, (control,), end)
    from dataclasses import replace

    from anygeometry.entities import OrientedEdge

    source = model.faces[face]
    changed = replace(source, loop=(source.loop[0], OrientedEdge(spline, True), *source.loop[2:]))
    # Owner decision 150 (2026-12-17): the control coordinate 2^-65 is accepted with every opt-in off; with an opt-in
    # on the B2 floor stands, as on main.
    r4_trim_membership.require_supported_input(_view(model, face, changed), face)
    for opt_in in _opt_ins():
        with opt_in():
            with pytest.raises(TrimMembershipRefusal, match="input_range: B2"):
                r4_trim_membership.require_supported_input(_view(model, face, changed), face)


def _view(model, face_id, face):
    from types import SimpleNamespace

    return SimpleNamespace(faces={face_id: face}, edges=model.edges, tolerance=model.tolerance,
                           vertex_position=model.vertex_position)


def test_a_coalesced_ruling_keeps_its_subdivision_vertices_in_range():
    """Codex r1 M1: the view drops the vertices that split a ruling, so the authored face is checked first."""
    from dataclasses import replace

    from anygeometry.entities import OrientedEdge
    from anygeometry.interior_edges import _coalesced_trim

    model, face = _sector()
    middle, = model.add_points([(2.0**-65, 5, 1)])
    source = model.faces[face]
    ruling = model.edges[source.loop[1].edge]
    first, second = model.add_line(ruling.start, middle), model.add_line(middle, ruling.end)
    split = replace(source, loop=(source.loop[0], OrientedEdge(first, True), OrientedEdge(second, True),
                                  *source.loop[2:]))
    # Owner decision 150 (2026-12-17): the vertex coordinate 2^-65 is accepted with every opt-in off; with an opt-in on
    # the B2 floor stands, as on main.
    _coalesced_trim(model, split)
    for opt_in in _opt_ins():
        with opt_in():
            with pytest.raises(TrimMembershipRefusal, match="input_range: B2"):
                _coalesced_trim(model, split)


def test_trim_only_validation_reports_the_refusal():
    """Codex r1 M2: with trim membership alone the legacy validator must not answer instead."""
    from anygeometry.r4_periodic_chart import validate_authored_angular_face

    model, face = _sector()
    model.set_document_settings(tolerance=_coarse(2.0**-60))
    with experimental_trim_membership():
        problems = validate_authored_angular_face(model, face)
    assert problems and "input_range: B3" in problems[0]


def test_saved_cone_graph_replay_checks_both_cone_cells():
    """Codex r1 H2: the cylinder owner is inside the range (extent 97.5), both cone cells (extent 130) are not."""
    from anygeometry.r4_cone_interior import replay_cone_graph_child
    from test_r4_cone_interior import _applied_cone_partition

    model, edge, cylinder, proof = _applied_cone_partition(2.0)
    record = model.add_interior_edge(edge, (cylinder,), proof)
    model.set_document_settings(tolerance=TolerancePolicy(length=120/2.0**52, relative_length=1e-11))
    certificate_for(model, cylinder)
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="input_range: B3"):
        replay_cone_graph_child(model, model.faces[record.provenance.cone_faces[0]])


def test_a_holed_face_with_an_algebraic_boundary_is_not_coalesced(monkeypatch):
    """Codex r2: the coalesced view holds the outer edges only, so a hole must end the recovery before it."""
    from dataclasses import replace

    from anygeometry import algebraic_trim_span, r4_algebraic_ports
    from anygeometry.curves import Arc
    from anygeometry.entities import OrientedEdge
    from anygeometry.interior_edges import _coalesced_trim

    model, face = _sector()
    source = model.faces[face]
    hole = model.add_line(*model.add_points([(4, 3, 0.5), (4, 3, 1.5)]))
    holed = replace(source, holes=((OrientedEdge(hole, True),),))
    rulings = {use.edge: model.edges[use.edge] for use in (source.loop[1], source.loop[3])}
    outer = replace(holed, loop=(source.loop[1], source.loop[3], source.loop[1]))
    view = _view(model, face, outer)
    view.edges = rulings
    # Stand-ins: the arcs count as algebraic spans and the port coalescing returns an outer-edges-only view.
    monkeypatch.setattr(algebraic_trim_span, "AlgebraicTrimSpan", Arc)
    monkeypatch.setattr(r4_algebraic_ports, "coalesce_loop", lambda *args: (view, outer))
    assert _coalesced_trim(model, holed) is None
