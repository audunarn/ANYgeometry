"""The array pre-selection of the beam step's box tests keeps the one-by-one loop's pairs, order and charge."""
import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, plan_intersections
from anygeometry import member_arrangements as members
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.plan_adoption import encode_intersection_plan
from anygeometry.tolerance import TolerancePolicy
from _exact_plan_comparison import exact_projection


def _apart(first, second, tolerance):
    (lo1, hi1), (lo2, hi2) = first, second
    return bool(np.any(hi1 < lo2-tolerance) or np.any(hi2 < lo1-tolerance))


def _boxes(seed, count=70):
    """Random boxes with touching, equal, zero-size, huge and far-from-origin ones among them."""
    rng = np.random.default_rng(seed)
    step = rng.choice([1., 1e-3, 1e7])
    boxes = []
    for _ in range(count):
        kind = rng.integers(7)
        lo = rng.integers(0, 6, 3)*step                 # a coarse grid: many exactly touching faces
        size = rng.integers(0, 3, 3)*step
        if kind == 0:
            size = np.zeros(3)
        elif kind == 1:
            size = np.full(3, 1e12)
        elif kind == 2 and boxes:
            lo, size = boxes[-1][0], boxes[-1][1]-boxes[-1][0]
        elif kind == 3:
            lo = lo + rng.choice([-1, 1])*rng.choice([1e-9, 2e-9, 5e-10])      # around the tolerance
        elif kind == 4:
            lo = lo + 1e15
        boxes.append((lo, lo+size))
    return boxes


@pytest.mark.parametrize('seed', range(40))
def test_axis_pairs_and_charge_equal_the_double_loop(seed):
    boxes = _boxes(seed)
    policy = TolerancePolicy(relative_length=1e-9 if seed % 2 else 1e-12)
    tolerances = np.array([policy.effective_length(float(np.linalg.norm(hi-lo))) for lo, hi in boxes])
    table = members._BoxTable.of(boxes)
    for i, box in enumerate(boxes):
        expected = [j for j in range(i+1, len(boxes))
                    if not _apart(box, boxes[j], max(tolerances[i], tolerances[j]))]
        skipped = []
        found = list(members._selected(range(len(boxes)),
                                       table.passing(*box, np.maximum(tolerances[i], tolerances), i+1), i+1,
                                       skipped.append))
        assert found == expected
        assert sum(skipped) + len(found) == len(boxes)-i-1
        assert all(count > 0 for count in skipped)


@pytest.mark.parametrize('seed', range(40))
def test_axis_face_selection_never_drops_a_kept_face(seed):
    class Face:
        surface = None

    class Model:
        tolerance = TolerancePolicy(relative_length=1e-9 if seed % 2 else 1e-12)
        faces = {}
    axes, faces = _boxes(seed, 40), dict(enumerate(_boxes(seed+1000, 25), 5))
    Model.faces = {face: Face() for face in faces}
    items = [(face, None) for face in faces]
    table = members._face_table(Model, items, faces)
    for axis in axes:
        skipped = []
        found = [face for face, _ in members._faces_in_reach(Model, items, table, *axis, skipped.append)]
        extent = np.linalg.norm(axis[1]-axis[0])
        kept = [face for face, box in faces.items() if not _apart(axis, box, Model.tolerance.effective_length(
            max(extent, np.linalg.norm(box[1]-box[0]))))]
        assert set(kept) <= set(found) and found == sorted(found)
        assert sum(skipped) + len(found) == len(faces)


def test_chunks_and_nan_keep_the_loop_answer(monkeypatch):
    boxes = _boxes(3, 50)
    boxes[7] = (np.array([np.nan, -np.inf, -np.inf]), np.full(3, np.inf))
    boxes[9] = (np.full(3, -np.inf), np.full(3, np.inf))
    padding = np.full(len(boxes), 1e-9)
    padding[11] = np.nan
    expected = [j for j in range(4, 50) if not _apart(boxes[2], boxes[j], padding[j])]
    assert {7, 9, 11} <= set(expected)
    for chunk in (1, 3, 46, 4096):
        monkeypatch.setattr(members, '_BOX_CHUNK', chunk)
        assert list(members._BoxTable.of(boxes).passing(*boxes[2], padding, 4)) == expected


def test_other_box_types_use_the_plain_loop():
    assert members._BoxTable.of([(np.zeros(3), (1., 1., 1.))]) is None
    assert members._BoxTable.of([(np.zeros(3, dtype=object), np.ones(3))]) is None
    assert members._BoxTable.of([(np.zeros(3), np.ones(2))]) is None


def _grid(count=5):
    """Beams on and beside two plates: crossing, touching, collinear, clear and far ones."""
    model = GeometryModel()
    for z in (0., 40.):
        model.add_plate(model.add_points(((0, 0, z), (6, 0, z), (6, 6, z), (0, 6, z))))
    lines = [((-1, i+.5, 0), (7, i+.5, 0)) for i in range(count)]
    lines += [((i+.5, -1, 0), (i+.5, 7, 0)) for i in range(count)]
    lines += [((3, 3, -2), (3, 3, 2)), ((6, 1, 0), (9, 1, 0)), ((20, 0, 0), (21, 0, 0)), ((7, .5, 0), (8, .5, 1)),
              ((1, 1, 39), (1, 1, 41)), ((100, 0, 0), (100, 1, 0))]
    for start, end in lines:
        model.add_member((model.add_line(*model.add_points((start, end))),))
    return model, (*(model.handle('face', f) for f in model.faces), *(model.handle('member', m) for m in model.members))


@pytest.fixture
def exhaustive(monkeypatch):
    """Switch to the one-by-one loop and record what reaches the two member predicates."""
    calls, real = [], members.plan_member_arrangements
    monkeypatch.setattr(members, 'curve_junctions', lambda a, b, _f=members.curve_junctions, **k:
                        calls.append(('axis', a, b)) or _f(a, b, **k))
    monkeypatch.setattr(members, '_face_hits', lambda c, d, *a, _f=members._face_hits, **k:
                        calls.append(('face', c, d.face_id)) or _f(c, d, *a, **k))

    def run(call, plain):
        import anygeometry.batch_intersections as batch
        monkeypatch.setattr(batch, 'plan_member_arrangements',
                            (lambda *a, skipped=None, **k: real(*a, **k)) if plain else real)
        calls.clear()
        return call(), list(calls)
    return run


def test_plan_and_predicate_sequence_equal_the_plain_loop(exhaustive):
    model, operands = _grid()
    for policy in ('connect', IntersectionBatchPolicy(member_connections=False),
                   IntersectionBatchPolicy(member_face_connections=False)):
        def call():
            return encode_intersection_plan(plan_intersections(model, operands, policy=policy), job_id='j')
        fast, plain = exhaustive(call, False), exhaustive(call, True)
        assert fast == plain
        assert plain[1]


def test_logical_charge_equals_the_plain_loop():
    from anygeometry.material_arrangement import MaterialDomain
    model, _ = _grid()
    totals = []
    for selected in (False, True):
        count = [0]

        def check(amount=1):
            count[0] += amount
        domains = {face: MaterialDomain.from_model(model, face) for face in sorted(model.faces)}
        members.plan_member_arrangements(model, set(model.members), domains, {f: [] for f in domains},
                                         {f: [] for f in domains}, check, skipped=check if selected else None)
        totals.append(count[0])
    assert totals[0] == totals[1]


def test_budget_edge_is_the_plain_loop(exhaustive):
    model, operands = _grid(2)

    def outcome(limits):
        def call():
            try:
                return encode_intersection_plan(plan_intersections(
                    model, operands, policy=IntersectionBatchPolicy(**limits)), job_id='j')
            except GeometryError as error:
                return str(error)
        fast, plain = exhaustive(call, False), exhaustive(call, True)
        assert fast == plain
        return fast[0]
    for name in ('max_predicates', 'max_candidate_pairs'):
        low, high = 0, 1 << 20                    # low refuses, high plans
        while high-low > 1:
            middle = (low+high)//2
            low, high = (low, middle) if type(outcome({name: middle})) is bytes else (middle, high)
        assert type(outcome({name: low})) is str and type(outcome({name: high})) is bytes and low > 0


def test_cancellation_is_polled_in_the_member_step():
    model, operands = _grid(2)
    polls = [0]

    def count():
        polls[0] += 1
        return False
    plan_intersections(model, operands, policy=IntersectionBatchPolicy(cancellation_check=count))
    total = polls[0]
    for stop in range(1, total+1, 7):
        polls[0] = 0
        with pytest.raises(GeometryError, match='cancelled'):
            plan_intersections(model, operands, policy=IntersectionBatchPolicy(
                cancellation_check=lambda: count() or polls[0] >= stop))


class _SmallNeedsMore(TolerancePolicy):
    """A policy that gives a small extent more than a large one."""

    def effective_length(self, extent=0.):
        return .1 if extent < 10. else 1e-9


def test_a_tolerance_policy_of_another_class_is_asked_for_every_pair():
    """Found in review: a tolerance that decreases with the extent lost a face that the one-by-one loop keeps."""
    model = GeometryModel(tolerance=_SmallNeedsMore())
    small = model.add_plate(model.add_points([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]))
    model.add_plate(model.add_points([(500, 500, 0), (600, 500, 0), (600, 600, 0), (500, 600, 0)]))
    a, b = model.add_points([(.2, .5, .01), (.8, .5, .01)])
    model.add_member([model.add_line(a, b)])
    operands = (*(model.handle('face', face) for face in model.faces),
                *(model.handle('member', member) for member in model.members))
    plan = plan_intersections(model, operands, policy='connect')
    one_by_one = plan_intersections(model, operands, policy=IntersectionBatchPolicy(max_predicates=10**6))
    assert any(row.face_id == small for row in plan.arrangements)
    for name in ('arrangements', 'contacts', 'axes'):
        assert exact_projection(getattr(plan, name)) == exact_projection(getattr(one_by_one, name))
