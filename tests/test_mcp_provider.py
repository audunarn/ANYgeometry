"""The ``geometry`` provider of the ``anyxmcp`` contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anygeometry import EntityRef, GeometryModel, read_geometry, write_geometry
from anygeometry.automation import describe_capabilities
from anygeometry.automation.planning import _OPERATIONS, _OPTIONAL, _PORTS, _REQUIRED
from anygeometry.editing import measure
from anygeometry.mcp_provider import ProviderError, provider
from anygeometry.operations import punch_hole
from anygeometry.surfaces import Cylinder

from test_measure_distance import Q, _quarter_shell

TARGET = "anygeometry.mcp_provider:provider"


def context(root: Path):
    def resolve_write(path, overwrite=False):
        made = root / path
        if made.exists() and not overwrite:
            raise FileExistsError(path)
        return made

    return {"resolve_read": lambda path: root / path, "resolve_write": resolve_write}


@pytest.fixture
def session(tmp_path):
    made = provider().open(context(tmp_path))
    yield made
    made.close()


def q(value, unit="m", frame="model_local"):
    return {"value": value, "unit": unit, "frame": frame}


def command(name, operation, **arguments):
    return {"name": name, "operation": operation, "arguments": arguments}


def run(session, *commands):
    plan = session.call("plan", {"commands": list(commands)})
    assert plan["applicable"], plan["diagnostics"]
    return session.call("apply", {"digest": plan["digest"]})


POINTS = ((0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0))


def plate_commands():
    made = [command(f"p{i}", "create_point", position=q(list(p))) for i, p in enumerate(POINTS, 1)]
    made.append(command("deck", "create_plate", vertices=[f"p{i}.vertex" for i in range(1, 5)]))
    return made


def refusal(session, name, arguments):
    with pytest.raises(Exception) as caught:
        session.call(name, arguments)
    return caught.value.code


def test_build_inspect_save_and_reopen(session, tmp_path):
    assert session.call("new", {})["entity_counts"] == {}
    applied = run(session, *plate_commands())
    face = applied["outputs"]["deck.face"]["handles"][0]
    assert face == {"kind": "face", "id": 1}

    listed = session.call("select", {"where": {"kind": "face"}})
    assert listed["total"] == 1 and listed["units"]["area"] == "m^2"
    assert listed["entities"][0]["area"] == pytest.approx(4.0 * 3.0)
    measured = session.call("query", {"operation": "measure", "handles": [face], "quantity": "area"})

    page = session.call("select", {"where": {"kind": "edge"}, "limit": 3, "offset": 2})
    assert page["total"] == 4
    assert [item["handle"]["id"] for item in page["entities"]] == [3, 4]
    detail = session.call("select", {"handles": [face], "detail": True})
    assert {"kind": "edge", "id": 1} in detail["entities"][0]["adjacent"]

    assert refusal(session, "new", {}) == "UNSAVED_CHANGES"
    assert session.call("write", {"path": "deck.json"})["written"] == "deck.json"
    with pytest.raises(FileExistsError):
        session.call("write", {"path": "deck.json"})
    reloaded = read_geometry(tmp_path / "deck.json")
    assert measured["value"] == measure(reloaded, EntityRef("face", 1), quantity="area").value
    opened = session.call("open", {"path": "deck.json"})
    assert opened["entity_counts"]["face"] == 1 and opened["unsaved_changes"] is False


def test_refusals(session):
    assert refusal(session, "summary", {}) == "NO_DOCUMENT"
    session.call("new", {})
    assert refusal(session, "new", {"bogus": 1}) == "UNKNOWN_FIELD"
    assert refusal(session, "select", {"where": {"kind": "face"}, "limit": True}) == "BAD_ARGUMENTS"
    assert refusal(session, "apply", {"digest": "0" * 64}) == "UNKNOWN_PLAN"
    assert refusal(session, "plan", {"commands": [command("p", "create_point", position=q([0, 0, 0]), z=1)]}) == "UNKNOWN_FIELD"
    assert refusal(session, "select", {"where": {"colour": "red"}}) == "UNSUPPORTED"

    first = session.call("plan", {"commands": [command("a", "create_point", position=q([0, 0, 0]))]})
    other = session.call("plan", {"commands": [command("b", "create_point", position=q([1, 0, 0]))]})
    session.call("apply", {"digest": first["digest"]})
    # The owner refuses a plan made for an earlier revision, and a second apply.
    assert refusal(session, "apply", {"digest": other["digest"]}) == "STALE_PLAN"
    assert refusal(session, "apply", {"digest": first["digest"]}) == "STALE_PLAN"
    assert session.call("summary", {})["entity_counts"] == {"vertex": 1}
    session.call("new", {"discard_changes": True})
    assert refusal(session, "apply", {"digest": other["digest"]}) == "UNKNOWN_PLAN"


def test_plan_store_is_bounded(session):
    session.call("new", {})
    digests = [
        session.call("plan", {"commands": [command("p", "create_point", position=q([i, 0, 0]))]})["digest"]
        for i in range(17)
    ]
    assert refusal(session, "apply", {"digest": digests[0]}) == "UNKNOWN_PLAN"
    session.call("apply", {"digest": digests[-1]})


def test_reference_matches_the_owner(session):
    made = session.call("reference", {})
    capabilities = describe_capabilities()
    assert set(made["commands"]) == set(capabilities["command_operations"]) == set(_OPERATIONS)
    assert set(made["selectors"]) == set(capabilities["selection_operators"])
    assert set(made["queries"]) == set(capabilities["query_operations"])
    for name, item in made["commands"].items():
        assert set(item["required"]) == _REQUIRED[name], name
        assert set(item["optional"]) == set(_OPTIONAL.get(name, ())), name
        assert tuple(item["ports"]) == _PORTS[name], name
    assert list(session.call("reference", {"names": ["rotate"]})["commands"]) == ["rotate"]
    assert refusal(session, "reference", {"names": ["spin"]}) == "UNKNOWN_NAME"


def test_every_documented_command_form_is_accepted(session):
    session.call("new", {})
    deck = run(session, *plate_commands())["outputs"]
    face = deck["deck.face"]["handles"][0]
    z = {"value": [0, 0, 1], "unit": "1", "frame": "model_local"}
    x = {"value": [1, 0, 0], "unit": "1", "frame": "model_local"}
    origin = q([0, 0, 0])
    angle = {"value": 10, "unit": "deg"}
    selector = {"where": {"kind": "face"}, "expected_cardinality": [1, 10]}
    run(session, command("m", "translate", targets=selector, vector=q([0, 0, 1])))
    run(session, command("m2", "translate", targets=[face], vector=q([0, 0, -1])))
    run(session, command("r", "rotate", targets=[face], axis_point=origin, axis_direction=z, angle=angle))
    run(session, command("v", "move", target={"kind": "vertex", "id": 1}, to=q([-1, 0, 1])))
    run(session, command("c", "copy", targets=[face], transform={"translate": q([0, 0, 5])}, group_prefix="c"))
    run(session, command("c2", "copy", targets=face, transform={"rotate": {
        "axis_point": q([200, 0, 0]), "axis_direction": z, "angle": {"value": 1.5, "unit": "rad"}}}))
    run(session, command("mi", "mirror", targets=[face], plane_point=q([10, 0, 0]), plane_normal=x))
    run(session, command("l", "pattern", targets=[face], pattern={
        "type": "linear", "direction": {"value": [0, -1, 0], "unit": "1", "frame": "model_local"},
        "spacing": {"value": 40, "unit": "m"}, "count": 2}))
    run(session, command("o", "pattern", targets=[face], pattern={
        "type": "circular", "axis_point": q([100, 0, 0]), "axis_direction": z, "angle": angle, "count": 2}))
    run(session, command("g", "pattern", targets=[face], pattern={
        "type": "rectangular", "directions": [z], "spacings": [{"value": 30, "unit": "m"}], "counts": [2]}))
    made = run(
        session,
        command("a", "create_point", position=q([0, 0, 50])),
        command("b", "create_point", position=q([1, 0, 50])),
        command("d", "create_point", position=q([0, 1, 50])),
        command("ab", "create_edge", start="a.vertex", end="b.vertex"),
        command("bd", "create_edge", start="b.vertex", end="d.vertex"),
        command("da", "create_edge", start="d.vertex", end="a.vertex"),
        command("tri", "create_face", edges=["ab.edge", "bd.edge", "da.edge"]),
        command("gr", "group", targets="tri.face", group="hatch"),
        command("tg", "tag", targets=["tri.face"], tags=["opening"]),
    )
    tri = made["outputs"]["tri.face"]["handles"][0]
    assert session.call("select", {"where": {"group": "hatch"}})["entities"][0]["tags"] == ["opening"]
    run(session, command("x", "delete", targets=[tri]))
    assert session.call("select", {"where": {"group": "hatch"}})["total"] == 0

    # A wall through a fresh deck.
    session.call("new", {"discard_changes": True})
    face = run(session, *plate_commands())["outputs"]["deck.face"]["handles"][0]
    wall = ([2, -1, -1], [2, 4, -1], [2, 4, 1], [2, -1, 1])
    crossing = run(
        session,
        *[command(f"w{i}", "create_point", position=q(p)) for i, p in enumerate(wall, 1)],
        command("wall", "create_plate", vertices=[f"w{i}.vertex" for i in range(1, 5)]),
    )["outputs"]["wall.face"]["handles"][0]
    applied = run(session, command("i", "imprint", first=face, second=crossing, policy="imprint"))
    assert applied["outputs"]["i.entity"]["total"] > 0


def test_every_documented_selector_and_query(session):
    session.call("new", {})
    outputs = run(session, *plate_commands())["outputs"]
    face = outputs["deck.face"]["handles"][0]
    part = outputs["deck.part"]["handles"][0]
    edge = {"kind": "edge", "id": 1}
    one = {"value": 1, "unit": "m"}
    examples = {
        "kind": "face", "handle": face, "handles": [face], "group": "none", "tag": "none", "owner": part,
        "incident_to": edge, "boundary_of": face, "connected_to": face, "curve_type": "Straight",
        "support_type": "Cylinder", "metadata": {"key": "a:b", "equals": 1},
        "aabb": {"min": q([0, 0, 0]), "max": q([1, 1, 1])}, "centroid_axis": {"axis": "x", "min": one},
        "nearest": {"point": q([0, 0, 0]), "max_distance": one, "limit": 1}, "length": {"min": one},
        "area": {"min": {"value": 1, "unit": "m^2"}}, "radius": {"min": one},
        "all": [{"kind": "face"}], "any": [{"kind": "face"}], "not": {"kind": "face"},
    }
    assert set(examples) == set(describe_capabilities()["selection_operators"])
    for name, value in examples.items():
        session.call("select", {"where": {name: value}})

    for quantity, handles in (
        ("position", [{"kind": "vertex", "id": 1}]), ("length", [edge]), ("area", [face]),
        ("perimeter", [face]), ("centroid", [face]), ("normal", [face]),
        ("angle", [edge, {"kind": "edge", "id": 2}]), ("distance", [edge, {"kind": "edge", "id": 3}]),
    ):
        session.call("query", {"operation": "measure", "handles": handles, "quantity": quantity})
    assert refusal(session, "query", {"operation": "measure", "handles": [face]}) == "BAD_ARGUMENTS"
    crossed = session.call("query", {"operation": "intersection", "handles": [edge, {"kind": "edge", "id": 2}]})
    assert crossed["length_unit"] == "m"


def test_conforms_to_the_host_contract():
    pytest.importorskip("anyxmcp")
    from anyxmcp.check import check_target

    assert check_target("geometry", TARGET) == []


def size(reply) -> int:
    return len(json.dumps(reply, separators=(",", ":")).encode("utf-8"))


def opened(session, tmp_path, model, name="model.json"):
    write_geometry(tmp_path / name, model)
    return session.call("open", {"path": name, "discard_changes": True})


def test_a_distance_and_a_normal_say_how_good_they_are(session, tmp_path):
    model = GeometryModel()
    a, b, c, d = model.add_points(((0, 0, 0), (4, 0, 0), (1, -1, 0), (1, 1, 0)))
    model.add_line(a, b), model.add_line(c, d)
    model.add_spline(*model.add_points(((0, 5, 0),)), model.add_points(((2, 7, 0),)), *model.add_points(((4, 5, 0),)))
    model.add_plate(model.add_points(((0, 0, 9), (2, 0, 9), (2, 2, 9), (0, 2, 9))))
    opened(session, tmp_path, model)

    def ask(quantity, *handles):
        return session.call("query", {"operation": "measure", "quantity": quantity,
                                      "handles": [{"kind": kind, "id": number} for kind, number in handles]})

    crossing = ask("distance", ("edge", 1), ("edge", 2))
    assert (crossing["accuracy"], crossing["note"]) == ("exact", "") and crossing["value"] == pytest.approx(0, abs=1e-9)
    spline = ask("distance", ("edge", 1), ("edge", 3))
    assert spline["accuracy"] == "approximate" and spline["method"].startswith("approximate: ")
    assert "Spline" in spline["method"] and spline["method"].endswith("the real distance can be smaller")
    normal = ask("normal", ("face", 1))
    assert normal["accuracy"] == "exact" and normal["witnesses"] == [[1, 1, 9]]
    assert not {"accuracy", "note"} & set(ask("length", ("edge", 1)))
    with pytest.raises(ProviderError, match="circular arc") as caught:
        ask("radius", ("edge", 1))
    assert caught.value.code == "UNSUPPORTED"


def test_the_distance_to_a_face_respects_its_hole(session, tmp_path):
    model = GeometryModel()
    model.add_plate(model.add_points(((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0))))
    punch_hole(model, 1, (1, 1, 0), 0.5)
    corners = model.add_points(((0, 0, 5), (4, 0, 5), (4, 3, 6), (0, 3, 5)))
    warped = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])])
    centre = {"kind": "vertex", "id": model.add_point(1, 1, 0)}
    opened(session, tmp_path, model)

    def ask(*handles):
        return session.call("query", {"operation": "measure", "quantity": "distance", "handles": list(handles)})

    for handles in (({"kind": "face", "id": 1}, centre), (centre, {"kind": "face", "id": 1})):
        made = ask(*handles)
        assert made["accuracy"] == "exact" and made["value"] == pytest.approx(0.5)
        assert made["method"].startswith("exact: ")
    made = ask(centre, {"kind": "face", "id": warped})
    assert made["accuracy"] == "approximate" and made["method"] == "approximate: " + made["note"]
    assert made["note"].endswith("the real distance can be smaller or larger")


def test_a_distance_the_kernel_cannot_give_honestly_is_refused_by_name(session, tmp_path):
    model = GeometryModel()
    tube = _quarter_shell(model, 0., 100.)      # with a display map that leaves its surface
    model.set_face_parameterization(tube.id, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.4, 100, 0, Q))
    edge = model.add_line(*model.add_points(((.84, 1.12, 49), (.84, 1.12, 51))))
    opened(session, tmp_path, model)
    with pytest.raises(ProviderError, match=f"cannot measure the distance between edge {edge} and face {tube.id}") as caught:
        session.call("query", {"operation": "measure", "quantity": "distance",
                               "handles": [{"kind": "face", "id": tube.id}, {"kind": "edge", "id": edge}]})
    assert caught.value.code == "UNSUPPORTED"


def test_a_truncated_selection_is_refused_and_paging_says_more(session, tmp_path):
    model = GeometryModel()
    model.add_points([(i, 0, 0) for i in range(1001)])
    opened(session, tmp_path, model)
    for cardinality, code in (([1000, 1000], "AMBIGUOUS_SELECTION"), ([1, 1000], "AMBIGUOUS_SELECTION")):
        grouped = command("g", "group", group="all", targets={
            "where": {"kind": "vertex"}, "expected_cardinality": cardinality})
        assert refusal(session, "plan", {"commands": [grouped]}) == code
    page = session.call("select", {"where": {"kind": "vertex"}, "limit": 2})
    assert (page["total"], page["more"], page["only_first_listable"]) == (1001, True, 1000)
    last = session.call("select", {"where": {"kind": "vertex"}, "limit": 500, "offset": 500})
    assert len(last["entities"]) == 500 and last["more"]
    few = session.call("select", {"handles": [{"kind": "vertex", "id": 1}]})
    assert few["total"] == 1 and not few["more"] and "only_first_listable" not in few


def test_replies_name_the_document_first(session):
    session.call("new", {})
    face = run(session, *plate_commands())["outputs"]["deck.face"]["handles"][0]
    summary = session.call("summary", {})
    for reply in (
        summary,
        session.call("select", {"where": {"kind": "face"}}),
        session.call("query", {"operation": "measure", "handles": [face], "quantity": "area"}),
        session.call("query", {"operation": "intersection",
                               "handles": [{"kind": "edge", "id": 1}, {"kind": "edge", "id": 2}]}),
    ):
        keys = list(reply)
        assert keys.index("model_id") < 2 and keys.index("revision") < 3
        assert (reply["model_id"], reply["revision"]) == (summary["model_id"], summary["revision"])
    assert "short handle" in provider().guide.lower() and len(provider().guide) <= 1500
    foreign = {**face, "model_id": "00000000-0000-0000-0000-000000000001"}
    assert refusal(session, "select", {"handles": [foreign]}) == "WRONG_MODEL"


def test_large_batches_and_documents_have_bounded_replies(session, tmp_path):
    session.call("new", {})
    batch = [command(f"p{i}", "create_point", position=q([i, 0, 0])) for i in range(50)]
    points = [f"p{i}.vertex" for i in range(50)]
    batch += [command(f"g{i}" + "x" * 50, "group", targets=points, group=f"g{i}") for i in range(64)]
    plan = session.call("plan", {"commands": batch})
    assert size(plan) <= 60_000 and plan["applicable"]
    applied = session.call("apply", {"digest": plan["digest"]})
    assert size(applied) <= 60_000
    assert len(applied["outputs"]) + applied.get("outputs_omitted", 0) == 50 + 64
    # Existing inputs of a second batch over the new vertices.
    again = session.call("plan", {"commands": [
        command(f"t{i}", "tag", targets=[{"kind": "vertex", "id": j} for j in range(1, 51)], tags=[f"t{i}"])
        for i in range(256)
    ]})
    assert size(again) <= 60_000

    model = GeometryModel()
    point = model.add_points(((0, 0, 0),))[0]
    for name in ("n" * 60_100, "deck"):
        model.add_to_group(name, [EntityRef("vertex", point)])
    reply = opened(session, tmp_path, model)
    assert size(reply) <= 60_000 and reply["groups_total"] == 2 and reply["groups"] == ["deck"]


def test_an_evicted_plan_is_named(session):
    session.call("new", {})
    plans = [
        session.call("plan", {"commands": [command("p", "create_point", position=q([i, 0, 0]))]})
        for i in range(17)
    ]
    assert plans[-1]["evicted_plans"] == [plans[0]["digest"]]
    assert "evicted_plans" not in plans[0]
