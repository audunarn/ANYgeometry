"""The ``geometry`` domain of the ``anyxmcp`` provider contract (version 1).

It exposes one geometry document: create or open it, inspect and select
entities, measure, plan and apply command batches, and save it.  Everything is
delegated to :mod:`anygeometry.automation` and the document reader and writer.

The module is transport-neutral data: operation records (name, summary, effect,
JSON Schema) and a session with ``call(name, arguments)``.  It imports no MCP,
``anyxmcp`` or LLM package, and runs no supplied code.

The session fills the protocol header (``protocol_version``, ``request_id``,
``model_id``, ``expected_revision``) and the ``model_id`` of a handle written as
``{"kind": ..., "id": ...}``.  Such a short handle belongs to the document that
is open when it is used.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import count
from json import dumps

from . import __version__
from .errors import GeometryError

_MAX_PLANS = 16
_MAX_LISTED = 50
_MAX_NAMES = 100
_SELECT_CAP = 1000
# The host refuses a reply over 60000 bytes, even for an edit that was done.
_MAX_BLOCK = 20_000
_MAX_NAME_BLOCK = 8_000

_OPERATIONS = (
    "create_point", "create_edge", "create_face", "create_plate", "translate", "rotate",
    "move", "copy", "mirror", "pattern", "group", "tag", "delete", "imprint",
)


class ProviderError(Exception):
    """A refusal with a stable code."""

    def __init__(self, code: str, message: str, *, path: str | None = None, details: Mapping[str, object] | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.path = code, message, path
        self.details = {} if details is None else dict(details)


def _size(value) -> int:
    return len(dumps(value, separators=(",", ":")))


def _names(names):
    """The first whole names that fit; a cut name could not be used again."""

    shown = []
    for name in names:
        if len(shown) < _MAX_NAMES and _size([*shown, name]) <= _MAX_NAME_BLOCK:
            shown.append(name)
    return shown


def _schema(properties=None, required=()):
    return {"type": "object", "additionalProperties": False, "properties": dict(properties or {}), "required": list(required)}


def _check(value, schema, path="$"):
    """Validate the schema subset used here (strict: a Boolean is not a number)."""

    kind = schema.get("type")
    types = {"object": Mapping, "array": (list, tuple), "string": str, "integer": int, "boolean": bool}
    if kind is not None and (not isinstance(value, types[kind]) or (kind == "integer" and isinstance(value, bool))):
        raise ProviderError("BAD_ARGUMENTS", f"{path} must be of type {kind}", path=path)
    if "enum" in schema and value not in schema["enum"]:
        raise ProviderError("BAD_ARGUMENTS", f"{path} must be one of {schema['enum']}", path=path)
    if "minimum" in schema and value < schema["minimum"] or "maximum" in schema and value > schema["maximum"]:
        raise ProviderError("BAD_ARGUMENTS", f"{path} is out of range", path=path)
    if kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise ProviderError("BAD_ARGUMENTS", f"{path} has a wrong number of items", path=path)
        for index, item in enumerate(value):
            _check(item, schema.get("items", {}), f"{path}[{index}]")
    if kind == "object" and "properties" in schema:
        unknown = sorted(set(value) - set(schema["properties"]))
        if unknown:
            raise ProviderError("UNKNOWN_FIELD", f"unknown arguments {unknown}", path=path)
        missing = sorted(set(schema.get("required", ())) - set(value))
        if missing:
            raise ProviderError("BAD_ARGUMENTS", f"missing arguments {missing}", path=path)
        for key, item in value.items():
            _check(item, schema["properties"][key], f"{path}.{key}")


_PATH = {"type": "string", "description": "file path inside the server root; .gz is gzip"}
_DISCARD = {"type": "boolean", "description": "true drops unsaved changes"}
_HANDLES = {
    "type": "array", "items": {"type": "object"}, "minItems": 1, "maxItems": 1000,
    "description": 'entity handles {"kind":"face","id":1}',
}
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 500, "description": "items per page, default 50"}
_OFFSET = {"type": "integer", "minimum": 0, "description": "items to skip, default 0"}

_SCHEMAS = {
    "new": _schema({"discard_changes": _DISCARD}),
    "open": _schema({"path": _PATH, "discard_changes": _DISCARD}, ["path"]),
    "summary": _schema(),
    "reference": _schema({
        "names": {"type": "array", "items": {"type": "string"}, "maxItems": 64,
                  "description": "command, selector or query names; omit for all"},
    }),
    "select": _schema({
        "where": {"type": "object", "description": 'one selector, e.g. {"kind":"face"}; see reference'},
        "handles": _HANDLES,
        "order_by": {"enum": ["handle", "centroid", "bounds", "length", "area", "radius", "distance"],
                     "type": "string", "description": "sort key, default handle"},
        "descending": {"type": "boolean"},
        "detail": {"type": "boolean", "description": "true adds adjacent handles"},
        "limit": _LIMIT,
        "offset": _OFFSET,
    }),
    "query": _schema({
        "operation": {"type": "string", "enum": ["measure", "intersection"]},
        "handles": {**_HANDLES, "maxItems": 2, "description": "1 or 2 handles; intersection needs 2"},
        "quantity": {"type": "string", "description": "measure only, required",
                     "enum": ["position", "length", "area", "perimeter", "radius", "centroid", "normal", "angle", "distance"]},
    }, ["operation", "handles"]),
    "plan": _schema({
        "commands": {
            "type": "array", "minItems": 1, "maxItems": 256,
            "description": "ordered {name, operation, arguments}; lengths carry units; see reference",
            "items": _schema({
                "name": {"type": "string", "description": "identifier, used in 'name.port' references"},
                "operation": {"type": "string", "enum": list(_OPERATIONS)},
                "arguments": {"type": "object", "description": "fields per operation: see reference"},
            }, ["name", "operation", "arguments"]),
        },
    }, ["commands"]),
    "apply": _schema({"digest": {"type": "string", "description": "digest returned by plan"}}, ["digest"]),
    "write": _schema({
        "path": _PATH,
        "overwrite": {"type": "boolean", "description": "true replaces an existing file"},
    }, ["path"]),
}

_SUMMARIES = {
    "new": ("edit", "Create an empty geometry model (units m)"),
    "open": ("edit", "Open a geometry document"),
    "summary": ("read", "Units, revision, bounds, entity counts, groups, unsaved state"),
    "reference": ("read", "Argument fields of every command, selector and query; read before plan or select"),
    "select": ("read", "List entities matching a selector or handles, with measurements"),
    "query": ("read", "Measure entities or classify the intersection of two"),
    "plan": ("edit", "Preview a command batch without changing the model; returns a digest"),
    "apply": ("edit", "Apply a planned batch once; refused when the model changed since plan"),
    "write": ("write", "Save the geometry document"),
}

_QUANTITY = (
    'Quantity = {"value": number or [x,y,z], "unit": unit, "frame": "model_local"|"world"}. '
    "Length units m mm cm in ft; angle rad deg; a direction has unit \"1\". "
    "Positions, vectors and directions need a frame."
)
_TARGETS = (
    'Targets = a handle, an array of handles and/or "name.port" of an earlier command, or a selector '
    '{"where": selector, "expected_cardinality": [min,max], "order_by"?, "descending"?}.'
)

_COMMANDS = {
    "create_point": (("position",), (), ("vertex",), "position: point Quantity"),
    "create_edge": (("start", "end"), (), ("edge",), 'start, end: vertex handle or "name.vertex"; straight edge'),
    "create_face": (("edges",), ("corners",), ("face",),
                    "edges: 3 or more edge handles or \"name.edge\" forming one loop; corners: four loop indices"),
    "create_plate": (("vertices",), (), ("part", "sheet", "face", "face_use", "coedge", "edge"),
                     'vertices: 3 or more ordered vertex handles or "name.vertex"; also makes edges, part and sheet'),
    "translate": (("targets", "vector"), (), ("entity",), "vector: non-zero length Quantity [x,y,z]"),
    "rotate": (("targets", "axis_point", "axis_direction", "angle"), (), ("entity",),
               "axis_point: point; axis_direction: direction; angle: non-zero angle Quantity"),
    "move": (("target", "to"), (), ("entity",), "target: exactly one vertex; to: point Quantity"),
    "copy": (("targets",), ("transform", "group_prefix"), ("entity",),
             'transform: {"translate": vector} or {"rotate": {"axis_point","axis_direction","angle"}}'),
    "mirror": (("targets", "plane_point", "plane_normal"), ("group_prefix",), ("entity",),
               "plane_point: point; plane_normal: direction"),
    "pattern": (("targets", "pattern"), ("group_prefix",), ("entity",),
                'pattern: {"type":"linear","direction","spacing": length,"count"} or '
                '{"type":"circular","axis_point","axis_direction","angle","count"} or '
                '{"type":"rectangular","directions":[],"spacings":[],"counts":[]}; counts 1..1000'),
    "group": (("targets", "group"), (), ("entity",), "group: name; targets are vertices, edges, faces"),
    "tag": (("targets", "tags"), (), ("entity",), "tags: array of strings; targets are vertices, edges, faces"),
    "delete": (("targets",), (), ("deleted",), "targets: handles to remove"),
    "imprint": (("first", "second", "policy"), (), ("entity", "relation"),
                'first, second: existing handles of two faces, two members, or a member and a face or sheet; '
                'policy: "reject", "reuse_existing", "weld", "imprint" or "keep_separate_part"'),
}

_SELECTORS = {
    "kind": 'kind name or array: vertex(point) edge face part sheet(plate) face_use coedge member member_edge_use attachment junction',
    "handle": "one handle",
    "handles": "array of handles",
    "group": "group name",
    "tag": "tag name",
    "owner": "part handle; entities that only that part owns",
    "incident_to": "handle; entities whose adjacency contains it",
    "boundary_of": "handle; entities in its adjacency",
    "connected_to": "handle; reachable within 8 adjacency steps",
    "curve_type": 'edge curve class, e.g. "Straight", "Arc", "Spline"',
    "support_type": 'face support class, e.g. "Cylinder"',
    "metadata": '{"key": "namespace:name", "equals": value}',
    "aabb": '{"min": point Quantity, "max": point Quantity}; bounding boxes that overlap',
    "centroid_axis": '{"axis": "x"|"y"|"z", "min"?: length, "max"?: length}; bounding-box centre',
    "nearest": '{"point": point, "max_distance": length, "limit": 1..1000}; only as the root selector',
    "length": '{"min"?: length, "max"?: length}; edges',
    "area": '{"min"?: area, "max"?: area}; units m^2 mm^2 cm^2 in^2 ft^2; faces',
    "radius": '{"min"?: length, "max"?: length}; arc edges',
    "all": "array of selectors (and)",
    "any": "array of selectors (or)",
    "not": "one selector",
}

_QUERIES = {
    "measure": "1 handle: position (vertex), length, radius (edge), area, perimeter, normal (face), centroid. "
               "2 handles: distance (vertices and edges only; faces are refused), "
               "angle (two edges, acute, at mid-points). distance and normal come with accuracy: exact, or approximate "
               "(from samples; method says why and what is known of the number)",
    "intersection": "2 handles; returns kind, dimension, quality and residual without changing the model",
}


class Provider:
    contract = 1
    domain = "geometry"
    version = __version__
    summary = "Build, inspect and edit ANYgeometry structural surface models"
    guide = (
        "One geometry document. 1) open a file or new. 2) summary, select, query to inspect. "
        "3) reference gives command and selector fields. 4) plan a batch (nothing changes), check "
        "diagnostics and counts, then apply its digest. 5) write to save.\n"
        "Every input length has a unit and frame; results are in the model units named in 'units', "
        "frame model_local. Handles are {kind,id}; ids are never reused in a document. A short handle "
        "means the document open now: compare model_id and revision in replies, or add model_id to "
        "the handle to have it checked. Within a batch refer to earlier results as 'name.port'.\n"
        "Limits: 256 commands per plan, 16 kept plans, 1000 entities per selection (a larger one is "
        "refused by plan), long reply lists are cut with totals, no undo, no curved-surface creation."
    )
    operations = tuple(
        {"name": name, "summary": _SUMMARIES[name][1], "effect": _SUMMARIES[name][0], "input_schema": _SCHEMAS[name]}
        for name in _SCHEMAS
    )

    def open(self, context):
        return Session(context)


def provider() -> Provider:
    return Provider()


class Session:
    """One document and its bounded plan store."""

    def __init__(self, context) -> None:
        self._context = context
        self._model = None
        self._path: str | None = None
        self._saved_revision = 0
        self._plans: dict[str, object] = {}
        self._requests = count(1)

    def close(self) -> None:
        self._model = None
        self._plans.clear()

    def call(self, name, arguments=None):
        from .automation import AutomationError
        from .automation.types import _plain

        if name not in _SCHEMAS:
            raise ProviderError("UNKNOWN_OPERATION", f"no operation {name!r}")
        arguments = {} if arguments is None else arguments
        _check(arguments, _SCHEMAS[name])
        try:
            return getattr(self, "_" + name)(**arguments)
        except AutomationError as error:
            # The owner's details are read-only mappings; hand out plain JSON.
            raise ProviderError(error.code, error.message, path=error.path, details=_plain(error.details)) from error

    # -- helpers ---------------------------------------------------------
    def _document(self):
        if self._model is None:
            raise ProviderError("NO_DOCUMENT", "no geometry document; use open or new")
        return self._model

    def _dirty(self) -> bool:
        return self._model is not None and self._model.revision != self._saved_revision

    def _replaceable(self, discard_changes: bool) -> None:
        if self._dirty() and not discard_changes:
            raise ProviderError("UNSAVED_CHANGES", "the open model has unsaved changes; write it or set discard_changes")

    def _bind(self, model, path):
        self._model, self._path, self._saved_revision = model, path, model.revision
        self._plans.clear()
        return self._summary()

    def _header(self):
        model = self._document()
        return {
            "protocol_version": 1,
            "request_id": f"mcp-{next(self._requests)}",
            "model_id": str(model.model_id),
            "expected_revision": model.revision,
        }

    def _full(self, value):
        """Add the model id to short handles ``{"kind", "id"}``."""

        if isinstance(value, Mapping):
            if set(value) == {"kind", "id"}:
                return {"model_id": str(self._model.model_id), **value}
            return {key: item if key == "metadata" else self._full(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._full(item) for item in value]
        return value

    def _short(self, value):
        if isinstance(value, Mapping):
            if set(value) == {"model_id", "kind", "id"} and value["model_id"] == str(self._model.model_id):
                return {"kind": value["kind"], "id": value["id"]}
            return {key: self._short(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._short(item) for item in value]
        return value

    def _units(self):
        units = self._model.units
        return {"length": units, "area": f"{units}^2", "frame": "model_local"}

    def _listed(self, key, groups):
        """``{key: {name: {total, handles}}}``, cut to fit the reply limit."""

        groups = [(name, items) for name, items in groups.items() if items]
        for entries, handles in ((len(groups), _MAX_LISTED), (len(groups), 8), (64, 3), (32, 0), (0, 0)):
            made = {
                name: {"total": len(items), "handles": self._short(items[:handles])}
                for name, items in groups[:entries]
            }
            if _size(made) <= _MAX_BLOCK:
                break
        omitted = len(groups) - len(made)
        return {key: made, **({f"{key}_omitted": omitted} if omitted else {})}

    # -- operations ------------------------------------------------------
    def _new(self, discard_changes=False):
        from .model import GeometryModel

        self._replaceable(discard_changes)
        return self._bind(GeometryModel(), None)

    def _open(self, path, discard_changes=False):
        from .serialization import read_geometry

        self._replaceable(discard_changes)
        return self._bind(read_geometry(self._context["resolve_read"](path)), path)

    def _summary(self):
        from .automation import describe_model

        model = self._document()
        made = describe_model(model, self._header())
        groups, tags = made["groups"], made["tags"]
        return {
            "model_id": made["model_id"],
            "revision": made["revision"],
            "path": self._path,
            "unsaved_changes": self._dirty(),
            "units": self._units(),
            "bounds_min_max": made["bounds"],
            "entity_counts": {key: value for key, value in made["entity_counts"].items() if value},
            "groups": _names(groups),
            "groups_total": len(groups),
            "tags": _names(tags),
            "tags_total": len(tags),
        }

    def _reference(self, names=None):
        known = set(_COMMANDS) | set(_SELECTORS) | set(_QUERIES)
        if names is not None and set(names) - known:
            raise ProviderError("UNKNOWN_NAME", f"no command, selector or query {sorted(set(names) - known)}",
                                details={"known": sorted(known)})
        wanted = known if names is None else set(names)
        made = {"quantity": _QUANTITY, "targets": _TARGETS}
        made["commands"] = {
            name: {"required": list(required), "optional": list(optional), "ports": list(ports), "arguments": text}
            for name, (required, optional, ports, text) in _COMMANDS.items() if name in wanted
        }
        made["selectors"] = {name: text for name, text in _SELECTORS.items() if name in wanted}
        made["queries"] = {name: text for name, text in _QUERIES.items() if name in wanted}
        return made

    def _select(self, where=None, handles=None, order_by="handle", descending=False, detail=False, limit=50, offset=0):
        from .automation import describe_entities, select_entities

        model = self._document()
        if (where is None) == (handles is None):
            raise ProviderError("BAD_ARGUMENTS", "give exactly one of where and handles")
        if handles is not None and (order_by != "handle" or descending):
            raise ProviderError("BAD_ARGUMENTS", "handles are returned in handle order; order with where")
        size = max(1, min(_SELECT_CAP, offset + limit))
        header = self._header()
        if handles is not None:
            del header["protocol_version"]
            result = describe_entities(model, self._full(handles), detail=detail, page_size=size, **header)
        else:
            result = select_entities(model, {
                **header, "where": self._full(where), "order_by": order_by,
                "descending": descending, "page_size": size, "detail": detail,
            })
        entities = result.to_dict()["entities"][offset:offset + limit]
        total = result.evidence.get("matched_count", result.total)
        return {
            "model_id": str(model.model_id),
            "revision": model.revision,
            "units": self._units(),
            "total": total,
            "offset": offset,
            "more": offset + len(entities) < total,
            **({"only_first_listable": result.total} if total > result.total else {}),
            **({"undecided": list(result.diagnostics)} if result.diagnostics else {}),
            "entities": [self._entity(item, detail) for item in entities],
        }

    def _entity(self, item, detail):
        made = {"handle": self._short(item["handle"])}
        for key in ("groups", "tags", "geometry_type"):
            if item[key]:
                made[key] = item[key]
        if item["owner"] is not None:
            made["part"] = item["owner"]["id"]
        for key, quantity in item["measurements"].items():
            made["bbox_center" if key == "centroid" else key] = quantity["value"]
        if item["bounds"] is not None:
            made["bounds_min_max"] = item["bounds"]
        if detail:
            adjacency = item["topology"]
            made["adjacent"] = self._short(adjacency["adjacency"])
            made["adjacent_truncated"] = adjacency["truncated"]
        return made

    def _query(self, operation, handles, quantity=None):
        from .automation import execute_query

        model = self._document()
        handles = self._full(handles)
        if quantity == "distance" and any(item.get("kind") == "face" for item in handles):
            raise ProviderError("UNSUPPORTED", "this provider does not offer the distance to a face; "
                                "use vertices or edges")
        if operation == "measure":
            if quantity is None:
                raise ProviderError("BAD_ARGUMENTS", "measure requires quantity")
            query = {"handles": handles, "quantity": quantity}
        else:
            if quantity is not None or len(handles) != 2:
                raise ProviderError("BAD_ARGUMENTS", "intersection takes two handles and no quantity")
            query = {"first": handles[0], "second": handles[1]}
        try:
            made = dict(execute_query(model, {**self._header(), "operation": operation, "arguments": query}))
        except GeometryError as error:
            if operation != "measure":
                raise
            raise ProviderError("UNSUPPORTED", str(error)) from error    # a quantity the kernel cannot measure
        del made["protocol_version"], made["request_id"]
        made = {"model_id": made.pop("model_id"), "revision": model.revision, **made}
        made["frame"] = "model_local"
        if operation == "intersection":
            made["length_unit"] = model.units
        elif made.get("accuracy") == "approximate":     # in words beside the number, not only as a mark
            made["method"] = "approximate: " + made["note"]
        elif quantity == "distance":
            made["method"] = "exact: the closest points of the entities themselves"
        return made

    def _plan(self, commands):
        from .automation import CommandBatch, plan_commands

        model = self._document()
        batch = CommandBatch.from_dict({
            **self._header(),
            "commands": [{**item, "arguments": self._full(item["arguments"])} for item in commands],
        })
        plan = plan_commands(model, batch)
        self._plans.pop(plan.digest, None)
        self._plans[plan.digest] = plan
        evicted = []
        while len(self._plans) > _MAX_PLANS:
            evicted.append(next(iter(self._plans)))
            del self._plans[evicted[-1]]
        made = plan.to_dict()
        diagnostics = made["diagnostics"]
        return {
            "digest": plan.digest,
            "revision": plan.revision,
            "applicable": not plan.diagnostics,
            "diagnostics": [item[:500] for item in diagnostics[:20]],
            "entity_count_change": made["expected_entity_counts"],
            "affected_bounds_min_max": made["affected_bounds"],
            "length_unit": model.units,
            **self._listed("existing_inputs", made["resolved_inputs"]),
            **({"evicted_plans": evicted} if evicted else {}),
        }

    def _apply(self, digest):
        from .automation import apply_plan

        model = self._document()
        plan = self._plans.get(digest)
        if plan is None:
            raise ProviderError("UNKNOWN_PLAN", "no kept plan has this digest; plan again")
        made = apply_plan(model, plan).to_dict()
        audit = made["changed_region_audit"]
        replacements = list(made["replacements"].items())[:_MAX_LISTED]
        while _size(dict(replacements)) > _MAX_BLOCK:
            del replacements[len(replacements) // 2:]
        return {
            "revision_before": made["revision_before"],
            "revision": made["revision_after"],
            "unsaved_changes": self._dirty(),
            **self._listed("outputs", made["outputs"]),
            "replacements": self._short(dict(replacements)),
            "replacements_total": len(made["replacements"]),
            "changed_region_audit": {
                key: audit[key][:500] if isinstance(audit[key], str) else audit[key] for key in ("clean", "certifiable", "completed", "verified", "issue_counts", "diagnostic")
                if key in audit
            },
        }

    def _write(self, path, overwrite=False):
        from .serialization import write_geometry

        model = self._document()
        target = self._context["resolve_write"](path, overwrite)
        write_geometry(target, model)
        self._path, self._saved_revision = path, model.revision
        return {"written": path, "revision": model.revision, "certified": False}
