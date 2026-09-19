"""Map captured freight-harness evidence to the current LoopOCEL profile.

Events are copied from explicit harness occurrences. Object relationships are
asserted from captured identities, never from timestamps or shared contents.
The standard-library-only converter does not consume the harness oracle.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


OBJECT_TYPES = (
    "Turn", "ProcessObject", "Prompt", "Response", "Instruction", "History",
    "ActionRequest", "Execution", "ActionResult",
)

RELATIONS = {
    "hasPrompt": ("Turn", "Prompt"),
    "hasResponse": ("Turn", "Response"),
    "hasNextTurn": ("Turn", "Turn"),
    "hasInstruction": ("Prompt", "Instruction"),
    "hasHistory": ("Prompt", "History"),
    "hasActionResult": ("Prompt", "ActionResult"),
    "hasActionRequest": ("Response", "ActionRequest"),
    "hasExecution": ("ActionRequest", "Execution"),
    "targetsObject": ("ActionRequest", "ProcessObject"),
    "actOn": ("Execution", "ProcessObject"),
    "producesResult": ("Execution", "ActionResult"),
    "resultOf": ("ActionResult", "ActionRequest"),
    "describesObject": ("ActionResult", "ProcessObject"),
    "hasSourcePrompt": ("History", "Prompt"),
    "hasSourceResponse": ("History", "Response"),
    "hasSourceActionResult": ("History", "ActionResult"),
}


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected a nonempty identifier, got {value!r}")
    return value


def _time(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Capture time must be an ISO timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Capture time needs an explicit timezone: {value}")
    return value


def convert(directory: Path) -> dict:
    """Read capture.jsonl, validate the mapping, and write loopocel.json."""
    directory = Path(directory)
    objects: dict[str, dict] = {}
    events: list[dict] = []
    event_ids: set[str] = set()
    edges: list[tuple[str, str, str]] = []
    deferred_layouts: list[tuple[str, list[str]]] = []
    deferred_histories: list[tuple[str, list[str]]] = []
    completed_executions: set[str] = set()

    def add_object(oid: str, typ: str, payload: object, time: str, *, reuse=False):
        oid = _identifier(oid)
        encoded = _json(payload)
        if oid in objects:
            existing = objects[oid]
            if (reuse and existing["type"] == typ
                    and existing["attributes"][0]["value"] == encoded):
                return existing
            raise ValueError(f"Duplicate or conflicting object identity: {oid}")
        obj = {"id": oid, "type": typ,
               "attributes": [{"name": "payload", "time": time, "value": encoded}],
               "relationships": []}
        objects[oid] = obj
        return obj

    def edge(source: str, qualifier: str, target: str):
        edges.append((_identifier(source), qualifier, _identifier(target)))

    with (directory / "capture.jsonl").open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                kind, time, data = record["kind"], _time(record["time"]), record["data"]
                if kind == "business_initial":
                    for oid, state in data["objects"].items():
                        obj = add_object(oid, "ProcessObject", state, time)
                        obj["attributes"].append({"name": "state", "time": time,
                                                  "value": _json(state)})
                elif kind == "instruction":
                    payload = {"messages": data["messages"]}
                    if "request_fields" in data:
                        if not isinstance(data["request_fields"], dict):
                            raise ValueError("Instruction request_fields must be an object")
                        payload["request_fields"] = data["request_fields"]
                    add_object(data["id"], "Instruction", payload, time, reuse=True)
                elif kind == "turn_start":
                    turn, prompt = data["id"], data["prompt_id"]
                    add_object(turn, "Turn", {"index": data["index"],
                                              "task_id": data["task_id"]}, time)
                    add_object(prompt, "Prompt", {"parameters": data["parameters"],
                                                  "layout": data["layout"]}, time)
                    edge(turn, "hasPrompt", prompt)
                    if data.get("previous_turn") is not None:
                        edge(data["previous_turn"], "hasNextTurn", turn)
                    history = data.get("history")
                    if history is not None:
                        add_object(history["id"], "History", {"sources": history["sources"]},
                                   time, reuse=True)
                        deferred_histories.append((history["id"], history["sources"]))
                    deferred_layouts.append((prompt, data["layout"]))
                elif kind == "response":
                    add_object(data["id"], "Response", {"provider": data["provider"],
                                                       "message": data["message"]}, time)
                    edge(data["turn_id"], "hasResponse", data["id"])
                elif kind == "action_request":
                    add_object(data["id"], "ActionRequest", {"name": data["name"],
                                                            "arguments": data["arguments"]}, time)
                    edge(data["response_id"], "hasActionRequest", data["id"])
                    for target in data["targets"]:
                        edge(data["id"], "targetsObject", target)
                elif kind == "execution_start":
                    add_object(data["id"], "Execution", {"outcome": "pending"}, time)
                    edge(data["request_id"], "hasExecution", data["id"])
                elif kind == "execution_finish":
                    oid = data["id"]
                    if oid in completed_executions:
                        raise ValueError(f"Execution finished twice: {oid}")
                    obj = objects[oid]
                    if obj["type"] != "Execution":
                        raise ValueError(f"Not an Execution: {oid}")
                    if (data["request_id"], "hasExecution", oid) not in edges:
                        raise ValueError(f"Execution request identity changed: {oid}")
                    obj["attributes"].append({"name": "payload", "time": time,
                                              "value": _json({"outcome": data["outcome"]})})
                    completed_executions.add(oid)
                    for target in data["acted_on"]:
                        edge(oid, "actOn", target)
                elif kind == "action_result":
                    add_object(data["id"], "ActionResult", {"message": data["message"],
                                                           "data": data["data"]}, time)
                    edge(data["id"], "resultOf", data["request_id"])
                    if data.get("execution_id") is not None:
                        edge(data["execution_id"], "producesResult", data["id"])
                    for target in data["describes"]:
                        edge(data["id"], "describesObject", target)
                elif kind == "business_change":
                    oid, state = data["id"], data["state"]
                    if data["created"]:
                        obj = add_object(oid, "ProcessObject", state, time)
                    else:
                        obj = objects[oid]
                        if obj["type"] != "ProcessObject":
                            raise ValueError(f"Business change targets non-business object: {oid}")
                    obj["attributes"].append({"name": "state", "time": time,
                                              "value": _json(state)})
                elif kind == "event":
                    eid = _identifier(data["id"])
                    if eid in event_ids:
                        raise ValueError(f"Duplicate event identity: {eid}")
                    event_ids.add(eid)
                    events.append({"id": eid, "type": _identifier(data["type"]), "time": time,
                                   "attributes": [], "relationships": data["relationships"]})
                else:
                    raise ValueError(f"Unknown capture kind: {kind}")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"capture.jsonl:{lineno}: {exc}") from exc

    for prompt, layout in deferred_layouts:
        for oid in layout:
            typ = objects[oid]["type"]
            qualifier = {"Instruction": "hasInstruction", "History": "hasHistory",
                         "ActionResult": "hasActionResult"}.get(typ)
            if qualifier is None:
                raise ValueError(f"Invalid direct Prompt member: {oid} ({typ})")
            edge(prompt, qualifier, oid)
    for history, sources in deferred_histories:
        if not sources:
            raise ValueError(f"History has no evidenced source: {history}")
        for oid in sources:
            typ = objects[oid]["type"]
            qualifier = {"Prompt": "hasSourcePrompt", "Response": "hasSourceResponse",
                         "ActionResult": "hasSourceActionResult"}.get(typ)
            if qualifier is None:
                raise ValueError(f"Invalid History source: {oid} ({typ})")
            edge(history, qualifier, oid)

    # Output-format requirements are residual Instruction content, even when
    # transported outside the messages array. Earlier captures already retain
    # response_format in the complete Prompt parameters. Extract that observed
    # field into its sole direct Instruction rather than inventing a new artifact
    # or event. Record the enriched payload at its first captured Prompt time;
    # this is completion of captured provenance, not a change of instructions.
    # An explicitly captured request_fields value must agree at every reuse.
    instruction_payloads = {
        oid: json.loads(obj["attributes"][0]["value"])
        for oid, obj in objects.items() if obj["type"] == "Instruction"
    }
    instruction_uses: dict[str, list[str]] = defaultdict(list)
    required_fields = {oid: dict(payload.get("request_fields", {}))
                       for oid, payload in instruction_payloads.items()}
    prompt_payloads = {oid: json.loads(obj["attributes"][0]["value"])
                       for oid, obj in objects.items() if obj["type"] == "Prompt"}
    for prompt, layout in deferred_layouts:
        instructions = list(dict.fromkeys(oid for oid in layout
                                         if objects[oid]["type"] == "Instruction"))
        for oid in instructions:
            instruction_uses[oid].append(prompt)
        parameters = prompt_payloads[prompt]["parameters"]
        if "response_format" not in parameters:
            continue
        owners = [oid for oid in instructions if "response_format" in required_fields[oid]]
        if not owners:
            if len(instructions) != 1:
                raise ValueError(f"Ambiguous Instruction provenance for {prompt}.response_format")
            owners = instructions
        for oid in owners:
            fields = required_fields[oid]
            if "response_format" in fields and fields["response_format"] != parameters["response_format"]:
                raise ValueError(f"Instruction content changed across reuse: {oid}.response_format")
            fields["response_format"] = parameters["response_format"]
    for oid, fields in required_fields.items():
        uses = instruction_uses[oid]
        for prompt in uses:
            parameters = prompt_payloads[prompt]["parameters"]
            for name, value in fields.items():
                if name not in parameters or parameters[name] != value:
                    raise ValueError(f"Instruction field mismatch: {oid}.{name} in {prompt}")
        payload = instruction_payloads[oid]
        if fields and fields != payload.get("request_fields", {}):
            payload["request_fields"] = fields
            first_use = min((objects[p]["attributes"][0]["time"] for p in uses),
                            key=lambda t: datetime.fromisoformat(t.replace("Z", "+00:00")))
            objects[oid]["attributes"].append({"name": "payload", "time": first_use,
                                               "value": _json(payload)})

    outgoing: dict[tuple[str, str], list[str]] = defaultdict(list)
    incoming: dict[tuple[str, str], list[str]] = defaultdict(list)
    for source, qualifier, target in dict.fromkeys(edges):
        if source not in objects or target not in objects:
            raise ValueError(f"Unresolved O2O reference: {(source, qualifier, target)}")
        actual = (objects[source]["type"], objects[target]["type"])
        if RELATIONS.get(qualifier) != actual:
            raise ValueError(f"Invalid O2O domain/range: {(source, qualifier, target)}")
        objects[source]["relationships"].append({"objectId": target, "qualifier": qualifier})
        outgoing[source, qualifier].append(target)
        incoming[target, qualifier].append(source)

    def count(mapping, oid, prop, low, high):
        n = len(mapping[oid, prop])
        if not low <= n <= high:
            raise ValueError(f"Invalid {prop} cardinality for {oid}: {n}")

    for oid, obj in objects.items():
        typ = obj["type"]
        if typ == "Turn":
            count(outgoing, oid, "hasPrompt", 1, 1)
            count(outgoing, oid, "hasResponse", 0, 1)
        elif typ in ("Prompt", "Response"):
            count(incoming, oid, "has" + typ, 1, 1)
        elif typ == "ActionRequest":
            count(incoming, oid, "hasActionRequest", 1, 1)
        elif typ == "Execution":
            count(incoming, oid, "hasExecution", 1, 1)
        elif typ == "ActionResult":
            count(outgoing, oid, "resultOf", 1, 1)
            count(incoming, oid, "producesResult", 0, 1)
            for execution in incoming[oid, "producesResult"]:
                if incoming[execution, "hasExecution"] != outgoing[oid, "resultOf"]:
                    raise ValueError(f"Result/Execution request mismatch: {oid}")

    # Iterative topological validation avoids recursion limits for longer logs.
    turns = {oid for oid, obj in objects.items() if obj["type"] == "Turn"}
    indegree = {oid: len(incoming[oid, "hasNextTurn"]) for oid in turns}
    ready = [oid for oid in turns if indegree[oid] == 0]
    visited = 0
    while ready:
        oid = ready.pop()
        visited += 1
        for target in outgoing[oid, "hasNextTurn"]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if visited != len(turns):
        raise ValueError("hasNextTurn contains a cycle")

    for event in events:
        seen = set()
        for relationship in event["relationships"]:
            target = _identifier(relationship["objectId"])
            qualifier = _identifier(relationship["qualifier"])
            if target not in objects:
                raise ValueError(f"Unresolved E2O reference: {event['id']} -> {target}")
            if (target, qualifier) in seen:
                raise ValueError(f"Duplicate E2O link in {event['id']}")
            seen.add((target, qualifier))

    log = {
        "objectTypes": [{"name": typ, "attributes": [
            {"name": name, "type": "string"}
            for name in (["payload", "state"] if typ == "ProcessObject" else ["payload"])
        ]} for typ in OBJECT_TYPES],
        "eventTypes": [{"name": typ, "attributes": []}
                       for typ in dict.fromkeys(event["type"] for event in events)],
        "objects": list(objects.values()),
        "events": events,
    }
    (directory / "loopocel.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = convert(args.directory)
    print(json.dumps({"objects": len(result["objects"]), "events": len(result["events"])}))
