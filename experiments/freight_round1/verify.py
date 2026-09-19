"""Independent, OCEL-only reconstruction of the freight round-one capture profile.

This module intentionally imports neither the harness nor its OCEL generator.
The source oracle is loaded only after reconstruction, for equality checks.
OCDFG discovery is reported separately from reconstruction: directly-follows
edges are descriptive activity associations, not inferred causal links.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback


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
CLASSES = {kind for pair in RELATIONS.values() for kind in pair}
STATE_OCCURRENCES = ("ProcessObject.Created", "ProcessObject.Registered", "ProcessObject.StateChanged")
# Older captures record instruction content before the actual request is sent, so
# only the response format may be completed afterwards, and only with the value
# the captured request itself carries.
ENRICHABLE_REQUEST_FIELDS = {"response_format"}


class VerificationError(ValueError):
    """Captured evidence violates this round's declared reconstruction contract."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.tzinfo is not None, f"Timestamp lacks timezone: {value}")
    return parsed.astimezone(timezone.utc)


def reconstruct(ocel: dict) -> dict:
    """Recover requests, output, execution chains and state without the oracle.

    A linear, unbranched task is this experiment's profile. The reference
    ontology itself permits branching. Explicit links determine continuation;
    Turn.index is checked against that path, never used to invent missing links.
    """
    objects = {obj["id"]: obj for obj in ocel["objects"]}
    require(len(objects) == len(ocel["objects"]), "Duplicate object identity")
    require(all(obj["type"] in CLASSES for obj in objects.values()), "Unknown object class")
    payloads = {}
    outgoing = defaultdict(lambda: defaultdict(list))
    incoming = defaultdict(lambda: defaultdict(list))
    for oid, obj in objects.items():
        attrs = [a for a in obj.get("attributes", []) if a["name"] == "payload"]
        require(bool(attrs), f"Payload required: {oid}")
        if obj["type"] not in ("Execution", "Instruction"):
            require(len(attrs) == 1, f"Exactly one immutable payload required: {oid}")
        attrs.sort(key=lambda a: utc(a["time"]))
        require(len({utc(a["time"]) for a in attrs}) == len(attrs),
                f"Ambiguous simultaneous payload versions: {oid}")
        require(all(isinstance(a["value"], str) for a in attrs), f"Payload must be a JSON string: {oid}")
        payloads[oid] = json.loads(attrs[-1]["value"])
        require(isinstance(payloads[oid], dict), f"Payload must decode to an object: {oid}")
        if obj["type"] == "Instruction" and len(attrs) > 1:
            # Older captures first register message content, then enrich its
            # provenance with actual response-format request fields. Existing
            # instruction content may never be overwritten by that enrichment.
            final = payloads[oid]
            for attr in attrs[:-1]:
                earlier = json.loads(attr["value"])
                require(earlier.get("messages") == final.get("messages"),
                        f"Instruction messages changed under one identity: {oid}")
                require(all(final.get("request_fields", {}).get(k) == v
                            for k, v in earlier.get("request_fields", {}).items()),
                        f"Instruction request fields overwritten: {oid}")
        seen = set()
        for rel in obj.get("relationships", []):
            target, qualifier = rel["objectId"], rel["qualifier"]
            require(target in objects, f"Dangling {qualifier}: {oid} -> {target}")
            require(qualifier in RELATIONS, f"Unknown object property: {qualifier}")
            require((obj["type"], objects[target]["type"]) == RELATIONS[qualifier],
                    f"Wrong domain/range for {qualifier}: {oid} -> {target}")
            require((target, qualifier) not in seen, f"Duplicate relationship: {oid} {qualifier} {target}")
            seen.add((target, qualifier))
            outgoing[oid][qualifier].append(target)
            incoming[target][qualifier].append(oid)

    def exactly_one(values, description):
        require(len(values) == 1, f"Exactly one {description} required; got {values}")
        return values[0]

    def members(oid, qualifier):
        return outgoing[oid].get(qualifier, [])

    # Ownership is validated independently of the supplied payload identifiers.
    for oid, obj in objects.items():
        if obj["type"] == "Prompt":
            exactly_one(incoming[oid]["hasPrompt"], f"Turn owner for Prompt {oid}")
        elif obj["type"] == "Response":
            exactly_one(incoming[oid]["hasResponse"], f"Turn owner for Response {oid}")
        elif obj["type"] == "ActionRequest":
            exactly_one(incoming[oid]["hasActionRequest"], f"Response owner for request {oid}")
        elif obj["type"] == "Execution":
            exactly_one(incoming[oid]["hasExecution"], f"request owner for Execution {oid}")
        elif obj["type"] == "ActionResult":
            exactly_one(members(oid, "resultOf"), f"request correspondence for ActionResult {oid}")
            require(len(incoming[oid]["producesResult"]) <= 1,
                    f"Multiple execution sources for result {oid}")
        elif obj["type"] == "Instruction":
            require(bool(incoming[oid]["hasInstruction"]), f"Unadmitted Instruction {oid}")
        elif obj["type"] == "History":
            require(bool(incoming[oid]["hasHistory"]), f"Unadmitted History {oid}")

    def expand_prompt(pid, active=()):
        require(pid not in active, f"Cyclic content provenance at {pid}")
        p = payloads[pid]
        require(isinstance(p.get("layout"), list), f"Missing ordered Prompt layout: {pid}")
        require(isinstance(p.get("parameters"), dict) and "messages" not in p["parameters"],
                f"Prompt parameters must exclude messages: {pid}")
        expected = {"Instruction": "hasInstruction", "History": "hasHistory", "ActionResult": "hasActionResult"}
        declared = {k: set() for k in expected}
        declared_fields = {}
        messages = []
        for cid in p["layout"]:
            require(cid in objects and objects[cid]["type"] in expected, f"Invalid Prompt constituent {cid}")
            kind = objects[cid]["type"]
            if kind == "ActionResult":
                require(source_position(cid) < source_position(pid),
                        f"Input result is not from an earlier Turn: {pid}/{cid}")
            declared[kind].add(cid)
            if kind == "Instruction":
                request_fields = payloads[cid].get("request_fields", {})
                require(isinstance(request_fields, dict), f"Invalid Instruction request fields: {cid}")
                for name, value in request_fields.items():
                    require(name in p["parameters"] and p["parameters"][name] == value,
                            f"Instruction/Prompt request field mismatch: {pid}.{name}")
                    require(name not in declared_fields or declared_fields[name] == value,
                            f"Conflicting Instruction request fields: {pid}.{name}")
                    declared_fields[name] = value
            messages.extend(expand_content(cid, active + (pid,)))
        for kind, qualifier in expected.items():
            require(declared[kind] == set(members(pid, qualifier)),
                    f"Prompt layout/{qualifier} membership mismatch: {pid}")
        if "response_format" in p["parameters"]:
            require("response_format" in declared_fields,
                    f"Unattributed residual response-format instruction: {pid}")
        return {**deepcopy(p["parameters"]), "messages": messages}

    def expand_content(oid, active=()):
        require(oid not in active, f"Cyclic content provenance at {oid}")
        kind, p = objects[oid]["type"], payloads[oid]
        if kind == "Instruction":
            require(isinstance(p.get("messages"), list), f"Invalid Instruction messages: {oid}")
            return deepcopy(p["messages"])
        if kind in ("Response", "ActionResult"):
            require(isinstance(p.get("message"), dict), f"Missing admitted message: {oid}")
            return [deepcopy(p["message"])]
        if kind == "History":
            require(isinstance(p.get("sources"), list), f"Missing ordered History sources: {oid}")
            source_qualifiers = {"Prompt": "hasSourcePrompt", "Response": "hasSourceResponse", "ActionResult": "hasSourceActionResult"}
            selected = {k: set() for k in source_qualifiers}
            messages = []
            for sid in p["sources"]:
                require(sid in objects and objects[sid]["type"] in source_qualifiers,
                        f"Invalid historical source: {sid}")
                source_type = objects[sid]["type"]
                require(source_position(sid) < source_position(active[0]),
                        f"History source is not from an earlier Turn: {oid}/{sid}")
                selected[source_type].add(sid)
                if source_type == "Prompt":
                    # This profile supports whole-source reuse only. Partial
                    # Prompt selection would need explicit fragment coordinates.
                    messages.extend(expand_prompt(sid, active + (oid,))["messages"])
                else:
                    messages.extend(expand_content(sid, active + (oid,)))
            for kind, qualifier in source_qualifiers.items():
                require(selected[kind] == set(members(oid, qualifier)),
                        f"History source/{qualifier} membership mismatch: {oid}")
            return messages
        raise VerificationError(f"Object cannot contribute Prompt messages: {oid}")

    turn_ids = {oid for oid, obj in objects.items() if obj["type"] == "Turn"}
    require(turn_ids, "No Turn objects")
    roots = [oid for oid in turn_ids if not incoming[oid]["hasNextTurn"]]
    require(len(roots) == 1, f"Expected one root for this unbranched task, found {len(roots)}")
    path, seen = [], set()
    current = roots[0]
    while current is not None:
        require(current not in seen, "Cycle in hasNextTurn")
        seen.add(current)
        path.append(current)
        successors = members(current, "hasNextTurn")
        require(len(successors) <= 1, "This run profile has one continuation per Turn")
        require(len(incoming[current]["hasNextTurn"]) <= 1, "This run profile has one predecessor per Turn")
        current = successors[0] if successors else None
    require(seen == turn_ids, "hasNextTurn does not reach every Turn")
    task_ids = {payloads[t].get("task_id") for t in path}
    require(len(task_ids) == 1 and None not in task_ids, "Inconsistent task scope")
    indices = [payloads[t].get("index") for t in path]
    require(all(type(index) is int for index in indices), "Turn indices must be integers")
    require(all(b == a + 1 for a, b in zip(indices, indices[1:])), "Turn indices disagree with direct continuation")

    positions = {tid: position for position, tid in enumerate(path)}

    def source_position(oid):
        kind = objects[oid]["type"]
        if kind == "ActionResult":
            request = exactly_one(members(oid, "resultOf"), f"request for {oid}")
            response = exactly_one(incoming[request]["hasActionRequest"], f"Response for {request}")
            owner = exactly_one(incoming[response]["hasResponse"], f"Turn for {response}")
        else:
            qualifier = "hasPrompt" if kind == "Prompt" else "hasResponse"
            owner = exactly_one(incoming[oid][qualifier], f"Turn for {oid}")
        return positions[owner]

    turns, request_turn, provenance = [], {}, []
    for pos, tid in enumerate(path):
        pid = exactly_one(members(tid, "hasPrompt"), f"Prompt for Turn {tid}")
        response_ids = members(tid, "hasResponse")
        require(len(response_ids) <= 1, f"Multiple Responses for Turn {tid}")
        rid = response_ids[0] if response_ids else None
        aids = members(rid, "hasActionRequest") if rid else []
        for aid in aids:
            request_turn[aid] = tid
        turns.append({"id": tid, "prompt_id": pid, "response_id": rid,
                      "request": expand_prompt(pid),
                      "provider_response": deepcopy(payloads[rid].get("provider")) if rid else None,
                      "message": deepcopy(payloads[rid].get("message")) if rid else None,
                      "previous_turn": path[pos - 1] if pos else None,
                      "action_request_ids": list(aids)})
        provenance.append({"turn_id": tid, "prompt_id": pid,
                           "layout": deepcopy(payloads[pid]["layout"]),
                           "histories": [{"id": cid, "sources": deepcopy(payloads[cid]["sources"])}
                                         for cid in payloads[pid]["layout"] if objects[cid]["type"] == "History"]})

    # Business-state versions are only admissible with the environment-side
    # occurrence that produced them, so the occurrences are indexed first.
    state_occurrences = defaultdict(lambda: defaultdict(list))
    for event in ocel["events"]:
        if event["type"] in STATE_OCCURRENCES:
            subjects = [rel["objectId"] for rel in event.get("relationships", []) if rel["qualifier"] == "subject"]
            require(len(subjects) == 1, f"State occurrence needs one subject: {event['id']}")
            state_occurrences[subjects[0]][event["type"]].append(utc(event["time"]))

    requests, executions, results, final_objects = [], [], [], {}
    instructions, histories = [], []
    for oid, obj in objects.items():
        p = payloads[oid]
        if obj["type"] == "ActionRequest":
            require(oid in request_turn, f"Unreachable ActionRequest {oid}")
            require(isinstance(p.get("name"), str) and isinstance(p.get("arguments"), dict),
                    f"Invalid ActionRequest payload: {oid}")
            requests.append({"id": oid, "turn_id": request_turn[oid], "name": p["name"], "arguments": deepcopy(p["arguments"])})
        elif obj["type"] == "Execution":
            aid = exactly_one(incoming[oid]["hasExecution"], f"request for Execution {oid}")
            output_ids = members(oid, "producesResult")
            require(len(output_ids) <= 1, "Round-one oracle profile records at most one result per Execution")
            for result_id in output_ids:
                require(members(result_id, "resultOf") == [aid], f"Execution/result request mismatch: {oid}")
            executions.append({"id": oid, "request_id": aid,
                               "result_id": output_ids[0] if output_ids else None,
                               "outcome": p.get("outcome"), "acted_on": sorted(members(oid, "actOn"))})
        elif obj["type"] == "ActionResult":
            execution_ids = incoming[oid]["producesResult"]
            results.append({"id": oid, "request_id": exactly_one(members(oid, "resultOf"), f"request for {oid}"),
                            "execution_id": execution_ids[0] if execution_ids else None,
                            "message": deepcopy(p.get("message")), "data": deepcopy(p.get("data"))})
        elif obj["type"] == "Instruction":
            instructions.append({"id": oid, "messages": deepcopy(p.get("messages")),
                                 "request_fields": deepcopy(p.get("request_fields", {}))})
        elif obj["type"] == "History":
            histories.append({"id": oid, "sources": deepcopy(p.get("sources"))})
        elif obj["type"] == "ProcessObject":
            state_attrs = [a for a in obj.get("attributes", []) if a["name"] == "state"]
            state_attrs.sort(key=lambda a: utc(a["time"]))
            require(len({utc(a["time"]) for a in state_attrs}) == len(state_attrs),
                    f"Ambiguous simultaneous state versions: {oid}")
            # The registration version is evidenced by the object's own payload
            # version; every later version needs its recorded state change, and
            # every recorded change needs its version.
            registered = min(utc(a["time"]) for a in obj["attributes"] if a["name"] == "payload")
            require(all(utc(a["time"]) >= registered for a in state_attrs),
                    f"State version precedes its registration: {oid}")
            changes = [utc(a["time"]) for a in state_attrs if utc(a["time"]) > registered]
            recorded = sorted(state_occurrences[oid]["ProcessObject.StateChanged"])
            require(len(changes) == len(recorded),
                    f"{len(changes)} state versions but {len(recorded)} recorded state changes: {oid}")
            for version, occurrence, following in zip(changes, recorded, changes[1:] + [None]):
                require(version <= occurrence and (following is None or occurrence < following),
                        f"State version {version.isoformat()} and its recorded change do not coincide: {oid}")
            creations = (state_occurrences[oid]["ProcessObject.Created"]
                         + state_occurrences[oid]["ProcessObject.Registered"])
            require(len(creations) <= 1, f"Multiple creation occurrences: {oid}")
            for occurrence in creations:
                require(registered <= occurrence and (not changes or occurrence < changes[0]),
                        f"Creation occurrence outside the registration boundary: {oid}")
            final_objects[oid] = json.loads(state_attrs[-1]["value"]) if state_attrs else deepcopy(p)
    events = []
    event_ids = set()
    for event in ocel["events"]:
        require(event["id"] not in event_ids, "Duplicate event identity")
        event_ids.add(event["id"])
        utc(event["time"])
        for rel in event.get("relationships", []):
            require(rel["objectId"] in objects, f"Dangling event participant: {event['id']}")
        events.append({k: deepcopy(event.get(k, [])) for k in ("id", "type", "time", "relationships")})
    return {"turns": turns, "requests": requests, "executions": executions,
            "results": results, "final_objects": final_objects, "events": events,
            "provenance": provenance,
            "instructions": sorted(instructions, key=lambda row: row["id"]),
            "histories": sorted(histories, key=lambda row: row["id"])}


def provenance_check(reconstructed: dict, capture_path: Path) -> dict:
    """Compare occurrence identities with raw capture only after OCEL decoding."""
    expected, parameters, captured_instructions, captured_histories = [], {}, {}, {}
    seen = set()
    for line in capture_path.read_text().splitlines():
        row = json.loads(line)
        data = row["data"]
        if row["kind"] == "instruction":
            require(captured_instructions.setdefault(data["id"], data) == data,
                    f"Conflicting captured Instruction records: {data['id']}")
            continue
        if row["kind"] != "turn_start":
            continue
        require(data["id"] not in seen, "Duplicate captured Turn")
        seen.add(data["id"])
        parameters[data["id"]] = data["parameters"]
        if data.get("history"):
            require(captured_histories.setdefault(data["history"]["id"], data["history"]) == data["history"],
                    f"Conflicting captured History records: {data['history']['id']}")
        expected.append({"turn_id": data["id"], "prompt_id": data["prompt_id"],
                         "layout": data["layout"],
                         "histories": [data["history"]] if data.get("history") else []})
    instruction_checks = []
    for row in reconstructed["instructions"]:
        captured = captured_instructions.get(row["id"])
        admitting = [item["turn_id"] for item in expected if row["id"] in item["layout"]]
        fields, basis = row["request_fields"], "captured instruction record"
        if captured is None:
            fields_match = False
        elif "request_fields" in captured:
            fields_match = fields == captured["request_fields"]
        else:
            basis = "captured request parameters"
            fields_match = bool(admitting) and set(fields) <= ENRICHABLE_REQUEST_FIELDS and all(
                parameters[turn].get(name) == value for turn in admitting for name, value in fields.items())
        instruction_checks.append({"id": row["id"], "captured": captured is not None,
                                   "messages_match": captured is not None and row["messages"] == captured["messages"],
                                   "request_fields_match": fields_match, "request_fields_basis": basis,
                                   "admitting_turns": admitting})
    instruction_objects_match = [row["id"] for row in reconstructed["instructions"]] == sorted(captured_instructions)
    history_objects_match = reconstructed["histories"] == [{"id": key, "sources": captured_histories[key]["sources"]}
                                                           for key in sorted(captured_histories)]
    return {"passed": bool(expected) and reconstructed["provenance"] == expected
            and instruction_objects_match and history_objects_match
            and all(row["messages_match"] and row["request_fields_match"] for row in instruction_checks),
            "turns": len(expected), "capture_sha256": hashlib.sha256(capture_path.read_bytes()).hexdigest(),
            "instruction_objects_match": instruction_objects_match,
            "history_objects_match": history_objects_match, "instruction_checks": instruction_checks,
            "scope": "Exact ordered Prompt constituent and History source identities, the Instruction/History object sets, and admitted Instruction content against captured records; no source input to the decoder."}


def compare_to_oracle(reconstructed: dict, oracle: dict) -> dict:
    """Compare actual reconstructed content, never use the oracle as a decoder."""
    checks = {}
    for key in ("turns", "requests", "executions", "results", "final_objects", "events"):
        actual, expected = deepcopy(reconstructed[key]), deepcopy(oracle[key])
        if key in ("requests", "executions", "results"):
            actual.sort(key=lambda row: row["id"])
            expected.sort(key=lambda row: row["id"])
        if key == "executions":
            for row in actual + expected:
                row["acted_on"] = sorted(row["acted_on"])
        if key == "events":
            for rows in (actual, expected):
                for row in rows:
                    row["time"] = utc(row["time"]).isoformat(timespec="microseconds")
                    row["relationships"].sort(key=lambda rel: (rel["objectId"], rel["qualifier"]))
                rows.sort(key=lambda row: row["id"])
        checks[key] = actual == expected
    return {"passed": all(checks.values()), "checks": checks,
            "mismatched_sections": [key for key, passed in checks.items() if not passed]}


def history_check(reconstructed: dict) -> dict:
    """Check accumulation from explicit prior output/result identities."""
    turns = reconstructed["turns"]
    results_by_request = defaultdict(list)
    for result in reconstructed["results"]:
        results_by_request[result["request_id"]].append(result)
    checks = []
    for previous, current in zip(turns, turns[1:]):
        appended = [previous["message"]]
        for request_id in previous["action_request_ids"]:
            appended.extend(result["message"] for result in results_by_request[request_id])
        expected = previous["request"]["messages"] + appended
        checks.append({"from_turn": previous["id"], "to_turn": current["id"],
                       "passed": current["request"]["messages"] == expected,
                       "previous_messages": len(previous["request"]["messages"]),
                       "appended_messages": len(appended),
                       "current_messages": len(current["request"]["messages"])})
    return {"passed": bool(checks) and all(row["passed"] for row in checks),
            "multi_turn": len(turns) >= 2, "checks": checks,
            "scope": "Exact JSON-message accumulation, including admitted assistant fields; no summarization or omission."}


def mutation_checks(ocel: dict, oracle: dict) -> dict:
    """Fault-injection checks on copies of the observed log; no model ablation."""
    checks = []
    for mutation in ("remove_hasNextTurn", "remove_producesResult", "reorder_prompt_layout", "alter_business_state"):
        changed = deepcopy(ocel)
        applied = False
        for obj in changed["objects"]:
            if mutation.startswith("remove_"):
                qualifier = mutation.removeprefix("remove_")
                index = next((i for i, edge in enumerate(obj.get("relationships", []))
                              if edge["qualifier"] == qualifier), None)
                if index is not None:
                    del obj["relationships"][index]
                    applied = True
            elif mutation == "reorder_prompt_layout" and obj["type"] == "Prompt":
                attr = next(a for a in obj["attributes"] if a["name"] == "payload")
                payload = json.loads(attr["value"])
                if len(payload["layout"]) >= 3:
                    payload["layout"][-1], payload["layout"][-2] = payload["layout"][-2], payload["layout"][-1]
                    attr["value"] = json.dumps(payload)
                    applied = True
            elif mutation == "alter_business_state" and obj["type"] == "ProcessObject":
                states = [a for a in obj["attributes"] if a["name"] == "state"]
                if states:
                    attr = max(states, key=lambda a: utc(a["time"]))
                    state = json.loads(attr["value"])
                    state["__verification_tamper__"] = True
                    attr["value"] = json.dumps(state)
                    applied = True
            if applied:
                break
        if not applied:
            checks.append({"mutation": mutation, "applied": False, "detected": False})
            continue
        try:
            comparison = compare_to_oracle(reconstruct(changed), oracle)
            checks.append({"mutation": mutation, "applied": True, "detected": not comparison["passed"],
                           "mismatched_sections": comparison["mismatched_sections"]})
        except VerificationError as exc:
            checks.append({"mutation": mutation, "applied": True, "detected": True, "structural_error": str(exc)})
    return {"passed": all(row["applied"] and row["detected"] for row in checks),
            "checks": checks, "scope": "Verification fault injection on in-memory copies; original captures and model settings unchanged."}


def business_evidence_check(ocel: dict, service_path: Path) -> dict:
    """Cross-check typed business links and execution-boundary object states.

    Request/result link expectations follow this freight API's explicit ID
    fields. State expectations come from the business service's separate audit
    journal, not from the converter's output or the reconstruction oracle.
    """
    objects = {obj["id"]: obj for obj in ocel["objects"]}
    business = {oid: obj for oid, obj in objects.items() if obj["type"] == "ProcessObject"}

    def first_time(obj):
        return min(utc(a["time"]) for a in obj["attributes"])

    def value(obj):
        attrs = [a for a in obj["attributes"] if a["name"] == "payload"]
        return json.loads(max(attrs, key=lambda a: utc(a["time"]))["value"])

    def links(obj, qualifier):
        return {edge["objectId"] for edge in obj["relationships"] if edge["qualifier"] == qualifier}

    def state_at(time):
        result = {}
        for oid, obj in business.items():
            if first_time(obj) > time:
                continue
            attrs = [a for a in obj["attributes"] if a["name"] == "state" and utc(a["time"]) <= time]
            result[oid] = json.loads(max(attrs, key=lambda a: utc(a["time"]))["value"]) if attrs else value(obj)
        return result

    link_checks = []
    for oid, obj in objects.items():
        if obj["type"] == "ActionRequest":
            expected = {argument for field, argument in value(obj)["arguments"].items()
                        if field.endswith("_id") and isinstance(argument, str)
                        and argument in business and first_time(business[argument]) <= first_time(obj)}
            link_checks.append({"object": oid, "property": "targetsObject", "passed": links(obj, "targetsObject") == expected})
        elif obj["type"] == "ActionResult":
            expected = {item["id"] for item in value(obj)["data"].get("objects", [])}
            link_checks.append({"object": oid, "property": "describesObject", "passed": links(obj, "describesObject") == expected})
    occurrences = {}
    for event in ocel["events"]:
        if event["type"] in ("Execution.Started", "Execution.Finished"):
            subjects = [rel["objectId"] for rel in event["relationships"] if rel["qualifier"] == "subject"]
            require(len(subjects) == 1, f"Execution occurrence needs one subject: {event['id']}")
            key = (subjects[0], event["type"])
            require(key not in occurrences, f"Duplicate execution boundary: {key}")
            occurrences[key] = utc(event["time"])
    rows = [json.loads(line) for line in service_path.read_text().splitlines() if line.strip()]
    state_checks = []
    for row in rows:
        eid = row["execution_id"]
        before = state_at(occurrences[eid, "Execution.Started"])
        after = state_at(occurrences[eid, "Execution.Finished"])
        state_checks.append({"execution_id": eid, "before_matches": before == row["before"],
                             "after_matches": after == row["after"]})
    execution_ids = {oid for oid, obj in objects.items() if obj["type"] == "Execution"}
    journal_ids = [row["execution_id"] for row in rows]
    journal_coverage = set(journal_ids) == execution_ids and len(journal_ids) == len(execution_ids)
    return {"passed": journal_coverage and all(row["passed"] for row in link_checks)
            and all(row["before_matches"] and row["after_matches"] for row in state_checks),
            "service_journal_sha256": hashlib.sha256(service_path.read_bytes()).hexdigest(),
            "journal_execution_coverage": journal_coverage, "business_link_checks": link_checks,
            "execution_boundary_states": state_checks,
            "scope": "All service execution boundary states, explicit ID request targets, and object IDs in returned descriptions; no inference that descriptions are fresh."}


def schema_path(directory: Path) -> Path:
    candidates = [directory / "ocel20-schema-json.json",
                  Path(__file__).parent / "ocel20-schema-json.json"]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Official OCEL 2.0 JSON schema unavailable")


def validate_schema(ocel: dict, directory: Path) -> dict:
    from jsonschema import Draft7Validator, FormatChecker
    source = schema_path(directory)
    validator = Draft7Validator(json.loads(source.read_text()), format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(ocel), key=lambda e: str(list(e.path)))
    return {"passed": not errors, "schema": str(source),
            "schema_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "errors": [{"path": list(error.path), "message": error.message} for error in errors]}


def reconstruct_pm4py(imported) -> dict:
    """Decode actual PM4Py tables without source JSON or the harness oracle.

    PM4Py stores initial object attribute values without their original time.
    The placeholder marks the initial version only; it is never used to claim
    an observed timestamp. Actual subsequent changes keep their recorded time.
    """
    import pandas as pd
    initial = "1970-01-01T00:00:00.000000+00:00"

    def timestamp(value):
        return value.to_pydatetime().astimezone(timezone.utc).isoformat(timespec="microseconds")

    objects = {}
    for row in imported.objects.to_dict("records"):
        oid = row["ocel:oid"]
        objects[oid] = {"id": oid, "type": row["ocel:type"], "attributes": [], "relationships": []}
        for name in ("payload", "state"):
            if name in row and not pd.isna(row[name]):
                objects[oid]["attributes"].append({"name": name, "value": row[name], "time": initial})
    for row in imported.object_changes.to_dict("records"):
        name = row["ocel:field"]
        require(name in ("payload", "state"), f"Unexpected native attribute change: {name}")
        objects[row["ocel:oid"]]["attributes"].append({"name": name, "value": row[name],
                                                       "time": timestamp(row["ocel:timestamp"])})
    for row in imported.o2o.to_dict("records"):
        objects[row["ocel:oid"]]["relationships"].append({"objectId": row["ocel:oid_2"],
                                                          "qualifier": row.get("ocel:qualifier")})
    events = {}
    for row in imported.events.to_dict("records"):
        events[row["ocel:eid"]] = {"id": row["ocel:eid"], "type": row["ocel:activity"],
                                   "time": timestamp(row["ocel:timestamp"]), "relationships": []}
    for row in imported.relations.to_dict("records"):
        events[row["ocel:eid"]]["relationships"].append({"objectId": row["ocel:oid"],
                                                        "qualifier": row.get("ocel:qualifier")})
    return reconstruct({"objects": list(objects.values()), "events": list(events.values())})


def pm4py_check(path: Path, source: dict, oracle: dict | None = None, *, output_directory: Path | None = None,
                capture_path: Path | None = None) -> dict:
    """Use the native public reader; explicitly measure transport losses."""
    import pm4py
    imported = pm4py.read_ocel2_json(str(path))
    model = pm4py.discover_ocdfg(imported)
    source_ids = {obj["id"] for obj in source["objects"]}
    imported_ids = set(imported.objects["ocel:oid"])
    source_events = {e["id"] for e in source["events"]}
    imported_events = set(imported.events["ocel:eid"])
    source_o2o = Counter((o["id"], r["objectId"], r["qualifier"])
                         for o in source["objects"] for r in o.get("relationships", []))
    imported_o2o = Counter((row["ocel:oid"], row["ocel:oid_2"], row.get("ocel:qualifier"))
                           for row in imported.o2o.to_dict("records"))
    source_e2o = Counter((e["id"], r["objectId"], r["qualifier"])
                         for e in source["events"] for r in e.get("relationships", []))
    imported_e2o = Counter((row["ocel:eid"], row["ocel:oid"], row.get("ocel:qualifier"))
                           for row in imported.relations.to_dict("records"))
    object_rows = {row["ocel:oid"]: row for row in imported.objects.to_dict("records")}
    lost_payloads = []
    for obj in source["objects"]:
        expected = next(a["value"] for a in obj["attributes"] if a["name"] == "payload")
        if obj["id"] not in object_rows or object_rows[obj["id"]].get("payload") != expected:
            lost_payloads.append(obj["id"])
    edge_rows = []
    for kind, edges in model.get("edges", {}).get("event_couples", {}).items():
        for (left, right), couples in edges.items():
            edge_rows.append({"object_type": kind, "source": left, "target": right,
                              "distinct_event_couples": len(couples)})
    event_count = Counter(e["type"] for e in source["events"])
    losses = {"missing_objects": sorted(source_ids - imported_ids),
              "extra_objects": sorted(imported_ids - source_ids),
              "missing_events": sorted(source_events - imported_events),
              "extra_events": sorted(imported_events - source_events),
              "missing_o2o": [list(edge) + [count] for edge, count in (source_o2o - imported_o2o).items()],
              "extra_o2o": [list(edge) + [count] for edge, count in (imported_o2o - source_o2o).items()],
              "missing_e2o": [list(edge) + [count] for edge, count in (source_e2o - imported_e2o).items()],
              "extra_e2o": [list(edge) + [count] for edge, count in (imported_e2o - source_e2o).items()],
              "missing_or_changed_payloads": sorted(lost_payloads)}
    report = {"ingestion_passed": True, "ocdfg_discovery_passed": True,
            "version": pm4py.__version__, "objects": len(imported.objects),
            "events": len(imported.events), "event_object_relations": len(imported.relations),
            "object_object_relations": len(imported.o2o), "object_changes": len(imported.object_changes),
            "activities": sorted(model.get("activities", [])),
            "object_types": sorted(model.get("object_types", [])),
            "qualified_graph_and_payload_preserved": not any(losses.values()), "losses": losses,
            "source_event_counts": dict(sorted(event_count.items())),
            "ocdfg_edges": sorted(edge_rows, key=lambda row: (row["object_type"], row["source"], row["target"])),
            "interpretation": "OCDFG records observed directly-follows relations; it is not exact task-loop or causal reconstruction."}
    if oracle is not None:
        try:
            recovered = reconstruct_pm4py(imported)
            # JSON and native paths use the same storage-order normalization.
            # Semantic Prompt/History sequence order remains significant.
            report["reconstruction_from_native_tables"] = compare_to_oracle(recovered, oracle)
            if capture_path is not None:
                # The native route is bound to captured evidence independently,
                # not only through the oracle comparison above.
                report["provenance_from_native_tables"] = provenance_check(recovered, capture_path)
            report["reconstruction_from_native_tables"]["normalizations"] = [
                "Equivalent timestamp strings compared as UTC instants",
                "Unordered E2O relationship rows sorted by object identity and qualifier",
                "Unordered event containers compared by event identity",
            ]
            (Path(output_directory) if output_directory is not None else path.parent).joinpath("reconstructed-from-pm4py.json").write_text(json.dumps(recovered, indent=2, ensure_ascii=False) + "\n")
        except (VerificationError, KeyError, TypeError, ValueError) as exc:
            report["reconstruction_from_native_tables"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    report["initial_object_attribute_timestamps"] = "Not preserved by native tables; not claimed reconstructed. A placeholder orders initial values before later changes."
    return report


def verify(directory: Path, output_directory: Path | None = None) -> dict:
    directory = Path(directory)
    output = Path(output_directory) if output_directory is not None else directory
    output.mkdir(parents=True, exist_ok=True)
    candidates = [directory / name for name in ("loopocel.json", "ocel.json", "trace.ocel.json")]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"No OCEL JSON in {directory}")
    ocel = json.loads(path.read_text())
    report = {"profile": "freight-round1-nine-class/1", "ocel_file": path.name,
              "ocel_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "eod_view": "retired", "reconstruction_input": "OCEL only; oracle excluded from decoding"}
    report["schema"] = validate_schema(ocel, directory)
    oracle = None
    try:
        recovered = reconstruct(ocel)
        (output / "reconstructed.json").write_text(json.dumps(recovered, indent=2, ensure_ascii=False) + "\n")
        oracle_path = directory / "harness-oracle.json"
        oracle = json.loads(oracle_path.read_text())
        report["oracle_sha256"] = hashlib.sha256(oracle_path.read_bytes()).hexdigest()
        report["reconstruction"] = compare_to_oracle(recovered, oracle)
        report["provenance"] = provenance_check(recovered, directory / "capture.jsonl")
        report["reconstruction"]["counts"] = {key: len(value) for key, value in recovered.items()}
        report["uncompressed_history"] = history_check(recovered)
        report["negative_controls"] = mutation_checks(ocel, oracle)
        service_path = directory / "service.jsonl"
        if service_path.is_file():
            report["business_evidence"] = business_evidence_check(ocel, service_path)
    except (VerificationError, KeyError, TypeError, ValueError) as exc:
        report["reconstruction"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        report["pm4py"] = pm4py_check(path, ocel, oracle, output_directory=output,
                                      capture_path=directory / "capture.jsonl")
    except Exception as exc:
        report["pm4py"] = {"ingestion_passed": False, "ocdfg_discovery_passed": False,
                            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    report["pm4py_reconstruction_passed"] = report["pm4py"].get("reconstruction_from_native_tables", {}).get("passed", False)
    report["passed"] = bool(report["schema"]["passed"] and report["reconstruction"]["passed"]
                            and report["pm4py"]["ingestion_passed"]
                            and report["pm4py"]["ocdfg_discovery_passed"]
                            and report["pm4py_reconstruction_passed"]
                            and report["pm4py"].get("qualified_graph_and_payload_preserved", False)
                            and report["pm4py"].get("provenance_from_native_tables", {}).get("passed", False)
                            and report.get("provenance", {}).get("passed", False)
                            and report.get("uncompressed_history", {}).get("passed", False)
                            and report.get("negative_controls", {}).get("passed", False)
                            and report.get("business_evidence", {}).get("passed", False))
    report["native_reader_lossless"] = False
    report["native_reader_lossless_scope"] = "No full OCEL round-trip claim: initial object-attribute timestamps are absent from native tables."
    (output / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="Write new verification outputs separately from frozen evidence")
    args = parser.parse_args()
    report = verify(args.directory, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
