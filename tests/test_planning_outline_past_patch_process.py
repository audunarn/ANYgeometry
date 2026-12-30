"""The worker processes plan a full-turn wall that goes past its stored patch, to the serial plan."""
from test_outline_past_the_stored_patch import CONNECT, UPRIGHT, WALLS, add_wall, level

from anygeometry import GeometryModel
from anygeometry.batch_intersections import plan_intersections
from anygeometry.runtime_diagnostics import collect_runtime_records


def test_worker_processes_plan_the_same(monkeypatch, tmp_path):
    """Partial walls, fitted or not, are declined by the workers and planned serially."""
    plans, ran = [], []
    for parallel in (False, True):
        model = GeometryModel(model_id="12345678-1234-4234-8234-123456789abc")
        faces = add_wall(model, UPRIGHT, WALLS["cylinder, full turn, above"][2], False, 0., 3.), level(model, UPRIGHT, 2.)
        if parallel:
            monkeypatch.setenv("ANYGEOMETRY_PLANNING_SCRATCH_ROOT", str(tmp_path / "planning"))
            monkeypatch.setenv("ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING", "1")
        with collect_runtime_records() as records:
            plans.append(plan_intersections(model, tuple(model.handle("face", face) for face in faces), policy=CONNECT))
        ran.append([row["disposition"] for row in records.get("parallel_planning", ())])
    assert plans[0].content_checksum == plans[1].content_checksum
    assert ran == [[], ["parallel"]]
