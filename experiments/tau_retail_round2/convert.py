"""Transcript-alternation tau-bench retail adapter; preserves partial inputs.

The canonical ontology is unchanged. This exports a partial asserted graph,
not a complete nine-class agent loop. Source message timestamps are a naive
record clock; a zero-offset analysis encoding is not a UTC/latency claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

SOURCE_URL = "https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions/gpt-5-2_sierra_2026-02-26/trajectories/gpt-5.2_high_retail_gpt-5.2_4trials.json"
SOURCE_SHA256 = "76ad0d0a0c9b7f96cd07e8ab7efda68a266ef6d9fda74620abdad57de64e0449"
CLASSES = ("Turn", "Prompt", "Instruction", "Response", "ActionRequest", "ActionResult", "ProcessObject")
RELATIONS = {
    "hasPrompt": ("Turn", "Prompt"),
    "hasResponse": ("Turn", "Response"),
    "hasNextTurn": ("Turn", "Turn"),
    "hasInstruction": ("Prompt", "Instruction"),
    "hasActionResult": ("Prompt", "ActionResult"),
    "hasActionRequest": ("Response", "ActionRequest"),
    "resultOf": ("ActionResult", "ActionRequest"),
    "targetsObject": ("ActionRequest", "ProcessObject"),
    "describesObject": ("ActionResult", "ProcessObject"),
}
ID_FIELDS = {"order_id": "Order", "user_id": "User", "product_id": "Product",
             "item_id": "Item", "item_ids": "Item", "new_item_ids": "Item"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def identities(value):
    """Conservative domain extraction: explicit typed ID fields only."""
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ID_FIELDS:
                values = child if key in ("item_ids", "new_item_ids") and isinstance(child, list) else [child]
                for item in values:
                    if isinstance(item, str) and item:
                        found.add((ID_FIELDS[key], item))
            found.update(identities(child))
    elif isinstance(value, list):
        for item in value:
            found.update(identities(item))
    return sorted(found)


def clock_encoding(timestamp):
    parsed = datetime.fromisoformat(timestamp)
    if parsed.tzinfo is not None:
        raise ValueError("This pinned source profile expects timezone-naive record clocks")
    return parsed.isoformat(timespec="microseconds") + "Z"


def convert(source: Path, output: Path):
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Source checksum mismatch: {digest}")
    dataset = json.loads(raw)
    objects, events = {}, []
    excluded, simulation_index = [], []
    input_blocks, pending_inputs = [], []

    def add(oid, typ, payload, timestamp):
        if oid in objects:
            if typ == "ProcessObject" and objects[oid]["attributes"][0]["value"] == encode(payload):
                return
            raise ValueError(f"Duplicate identity: {oid}")
        objects[oid] = {"id": oid, "type": typ, "attributes": [
            {"name": "payload", "time": clock_encoding(timestamp), "value": encode(payload)}
        ], "relationships": []}

    def link(oid, qualifier, other):
        pair = (objects[oid]["type"], objects[other]["type"])
        if RELATIONS.get(qualifier) != pair:
            raise ValueError(f"Invalid qualified relation: {oid}, {qualifier}, {other}")
        relation = {"objectId": other, "qualifier": qualifier}
        if relation not in objects[oid]["relationships"]:
            objects[oid]["relationships"].append(relation)

    def business(sim, content, timestamp):
        ids = []
        for kind, identity in identities(content):
            oid = f"sim:{sim}:object:{kind}:{quote(identity, safe='')}"
            add(oid, "ProcessObject", {"simulation_id": sim, "kind": kind,
                                      "business_id": identity}, timestamp)
            ids.append(oid)
        return ids

    def event(sim, index, message, typ, participants):
        # Multiple roles can legitimately point at one participant. Deduplicate
        # only an identical qualified edge, preserving all distinct roles.
        relations = [dict(objectId=o, qualifier=q) for o, q in sorted(set(participants))]
        events.append({"id": f"sim:{sim}:event:{index}", "type": typ,
                       "time": clock_encoding(message["timestamp"]),
                       "attributes": [{"name": "source_position", "value": encode({
                           "simulation_id": sim, "message_index": index,
                           "source_timestamp": message["timestamp"]})}],
                       "relationships": relations})

    for simulation in dataset["simulations"]:
        sim = simulation["id"]
        simulation_index.append({key: simulation[key] for key in
                                 ("id", "task_id", "trial", "termination_reason")})
        requests, results = {}, set()
        pending, previous_turn, previous_response_index = [], None, None
        turn_index = 0
        for index, message in enumerate(simulation["messages"]):
            role = message["role"]
            timestamp = message["timestamp"]
            wrapper = {"simulation_id": sim, "message_index": index, "message": message}
            if role == "assistant" and isinstance(message.get("raw_data"), dict):
                if not pending:
                    raise ValueError(f"Empty visible input block at {sim}/{index}")
                roles = [item[1]["role"] for item in pending]
                if roles != ["user"] and not all(role == "tool" for role in roles):
                    raise ValueError(f"Unsupported mixed input block at {sim}/{index}: {roles}")
                turn_index += 1
                turn_id = f"sim:{sim}:turn:{index}"
                prompt_id = f"sim:{sim}:prompt:{index}"
                response_id = f"sim:{sim}:response:{index}"
                add(response_id, "Response", wrapper, timestamp)
                add(turn_id, "Turn", {"simulation_id": sim, "message_index": index,
                    "turn_index": turn_index, "admission_basis": "transcript_alternation"}, timestamp)
                add(prompt_id, "Prompt", {"simulation_id": sim, "message_index": index,
                    "input_message_indices": [position for position, _ in pending],
                    "capture_completeness": "partial", "membership_basis": "transcript_alternation",
                    "capture_scope": "newly_visible_input"}, timestamp)
                link(turn_id, "hasPrompt", prompt_id)
                link(turn_id, "hasResponse", response_id)
                if previous_turn is not None:
                    link(previous_turn, "hasNextTurn", turn_id)
                participants = [(response_id, "response"), (turn_id, "turn"), (prompt_id, "prompt")]
                for input_index, input_message in pending:
                    if input_message["role"] == "user":
                        instruction_id = f"sim:{sim}:instruction:{input_index}"
                        add(instruction_id, "Instruction", {"simulation_id": sim,
                            "message_index": input_index, "message": input_message}, input_message["timestamp"])
                        link(prompt_id, "hasInstruction", instruction_id)
                        participants.append((instruction_id, "instruction"))
                    else:
                        result_id = f"sim:{sim}:result:{input_index}"
                        request_id = requests[input_message["id"]]
                        request_payload = json.loads(objects[request_id]["attributes"][0]["value"])
                        if request_payload["message_index"] != previous_response_index:
                            raise ValueError(f"Input result not from preceding Response at {sim}/{index}")
                        link(prompt_id, "hasActionResult", result_id)
                        participants.append((result_id, "inputResult"))
                input_blocks.append({"simulation_id": sim, "response_message_index": index,
                                     "input_message_indices": [position for position, _ in pending],
                                     "kind": "user" if roles == ["user"] else "tool_results",
                                     "size": len(pending)})
                pending = []
                previous_turn, previous_response_index = turn_id, index
                for call_index, call in enumerate(message.get("tool_calls") or []):
                    if call["id"] in requests:
                        raise ValueError(f"Duplicate source call ID in simulation {sim}")
                    if call["requestor"] != "assistant":
                        raise ValueError("Unsupported requestor")
                    request_id = f"sim:{sim}:request:{call['id']}"
                    requests[call["id"]] = request_id
                    add(request_id, "ActionRequest", {"simulation_id": sim,
                        "message_index": index, "call_index": call_index, "call": call}, timestamp)
                    link(response_id, "hasActionRequest", request_id)
                    participants.append((request_id, "request"))
                    for oid in business(sim, call["arguments"], timestamp):
                        link(request_id, "targetsObject", oid)
                        participants.append((oid, "requestedObject"))
                event(sim, index, message, "Response.Recorded", participants)
            elif role == "tool":
                if message["requestor"] != "assistant" or message["id"] not in requests:
                    raise ValueError(f"Unmatched tool result at {sim}/{index}")
                if message["id"] in results:
                    raise ValueError(f"Duplicate result in {sim}/{index}")
                results.add(message["id"])
                result_id = f"sim:{sim}:result:{index}"
                request_id = requests[message["id"]]
                add(result_id, "ActionResult", wrapper, timestamp)
                link(result_id, "resultOf", request_id)
                participants = [(result_id, "result"), (request_id, "request")]
                try:
                    content = json.loads(message["content"])
                except (json.JSONDecodeError, TypeError):
                    content = None
                for oid in business(sim, content, timestamp):
                    link(result_id, "describesObject", oid)
                    participants.append((oid, "describedObject"))
                event(sim, index, message, "ActionResult.Recorded", participants)
                pending.append((index, message))
            elif role == "user":
                pending.append((index, message))
            else:
                # The seeded greeting is not a provider-backed Response or a
                # newly visible user/tool input to a later model interaction.
                if role != "assistant" or index != 0 or message.get("tool_calls"):
                    raise ValueError("Unexpected assistant message without provider evidence")
                excluded.append({"simulation_id": sim, "message_index": index,
                                 "role": role, "reason": "seeded_greeting"})
        if set(requests) != results:
            raise ValueError(f"Calls/results mismatch in {sim}")
        if [message["role"] for _, message in pending] != ["user"]:
            raise ValueError(f"Unexpected terminal input block in {sim}")
        for index, message in pending:
            record = {"simulation_id": sim, "message_index": index,
                      "role": message["role"], "reason": "pending_input_without_following_provider_response"}
            pending_inputs.append(record)
            excluded.append(record)

    document = {"objectTypes": [{"name": c, "attributes": [{"name": "payload", "type": "string"}]} for c in CLASSES],
                "eventTypes": [{"name": t, "attributes": [{"name": "source_position", "type": "string"}]}
                               for t in ("Response.Recorded", "ActionResult.Recorded")],
                "objects": list(objects.values()), "events": events}
    output.mkdir(parents=True, exist_ok=True)
    (output / "loopocel.json").write_text(encode(document) + "\n")
    coverage = {
        "scope": "seven-class transcript-alternation graph with partial Prompt capture; not complete nine-class agent-loop reconstruction",
        "source_url": SOURCE_URL, "source_sha256": digest, "source_bytes": len(raw),
        "source_git_commit": dataset["info"]["git_commit"],
        "source_model": dataset["info"]["agent_info"],
        "population": "all 456 archived simulations; descriptive full-corpus feasibility, no held-out/generalization claim",
        "simulations": len(simulation_index), "tasks": len(dataset["tasks"]),
        "objects": len(objects), "events": len(events),
        "objects_by_type": dict(Counter(o["type"] for o in objects.values())),
        "o2o_by_qualifier": dict(Counter(r["qualifier"] for o in objects.values() for r in o["relationships"])),
        "e2o_by_qualifier": dict(Counter(r["qualifier"] for e in events for r in e["relationships"])),
        "unasserted_classes": {"History": "No captured selection/assembly provenance",
            "Execution": "No identified attempts or dispatch/start/finish evidence"},
        "temporal_admission": {
            "rule": "One Turn and partial Prompt per provider-backed Response; newly visible user/tool messages since the preceding Response, preserving source order and simulation boundaries",
            "source_policy": "Single-agent linear transcript; exclude initial seeded greeting; admit one user message or a nonempty block of tool results; retain terminal input without a following Response as pending",
            "turns": len(input_blocks), "prompts": len(input_blocks),
            "instructions": sum(block["size"] for block in input_blocks if block["kind"] == "user"),
            "next_turn_links": sum(r["qualifier"] == "hasNextTurn" for o in objects.values() for r in o["relationships"]),
            "input_result_references": sum(block["size"] for block in input_blocks if block["kind"] == "tool_results"),
            "classified_input_messages": sum(block["size"] for block in input_blocks),
            "block_kind_histogram": dict(Counter(block["kind"] for block in input_blocks)),
            "block_size_histogram": dict(sorted(Counter(block["size"] for block in input_blocks).items())),
            "pending_terminal_inputs": pending_inputs,
            "pending_terminal_input_count": len(pending_inputs),
            "capture_completeness": "partial", "capture_scope": "newly_visible_input",
            "history_policy": "Earlier messages and Responses are not automatically asserted as reused History",
            "event_incidence_policy": "New turn/prompt/instruction/inputResult roles belong to the existing Response.Recorded boundary; they do not assert input submission, model start, or execution timing",
        },
        "event_clock": "Naive source message-record clock encoded with +00:00 solely for OCEL date-time compatibility; true timezone and boundary latency unknown",
        "event_capture_boundary": "Source transcript records assistant output/tool result availability, not network receive timing",
        "business_identity_rule": "Per simulation world; explicit Order/User/Product/Item ID fields only; no snapshots, factual-state or mutation inference",
        "excluded_by_reason": dict(Counter(x["reason"] for x in excluded)),
        "excluded_messages": excluded, "simulation_index": simulation_index,
    }
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2, ensure_ascii=False) + "\n")
    return {k: coverage[k] for k in ("simulations", "tasks", "objects", "events", "objects_by_type", "o2o_by_qualifier")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output), indent=2))
