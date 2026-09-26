"""Independent reconstruction for the evidence-only tau retail capture profile.

No converter imports or original trace fallbacks are used by either decoder.
The source is consulted only after an OCEL graph has been reconstructed.
Transcript alternation admits Turn and partial Prompt structure without claiming
complete provider inputs. Tool-result messages do not expose an Execution
lifecycle or authoritative business state transitions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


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
CLASSES = {kind for pair in RELATIONS.values() for kind in pair}
SECTIONS = ("turns", "prompts", "instructions", "responses", "requests", "results", "process_objects")
IDENTITY_FIELDS = {"order_id": "Order", "user_id": "User",
                   "product_id": "Product", "item_id": "Item",
                   "item_ids": "Item", "new_item_ids": "Item"}
# The declared payload boundary of this profile. Every key is reconstructed and
# compared with the source oracle below, so any further key would assert content
# this evidence-only profile does not reconstruct (see coverage.excluded).
PAYLOAD_KEYS = {
    "Turn": {"simulation_id", "message_index", "turn_index", "admission_basis"},
    "Prompt": {"simulation_id", "message_index", "input_message_indices",
               "capture_completeness", "membership_basis", "capture_scope"},
    "Instruction": {"simulation_id", "message_index", "message"},
    "Response": {"simulation_id", "message_index", "message"},
    "ActionRequest": {"simulation_id", "message_index", "call_index", "call"},
    "ActionResult": {"simulation_id", "message_index", "message"},
    "ProcessObject": {"simulation_id", "kind", "business_id"},
}
PINNED_SOURCE_SHA256 = "76ad0d0a0c9b7f96cd07e8ab7efda68a266ef6d9fda74620abdad57de64e0449"


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def identities(value):
    """Independent evidence extraction: named explicit IDs, never tool effects."""
    result = set()
    if isinstance(value, dict):
        for field, item in value.items():
            if field in IDENTITY_FIELDS:
                candidates = item if field in ("item_ids", "new_item_ids") and isinstance(item, list) else [item]
                for candidate in candidates:
                    if isinstance(candidate, str) and candidate:
                        result.add((IDENTITY_FIELDS[field], candidate))
            result.update(identities(item))
    elif isinstance(value, list):
        for item in value:
            result.update(identities(item))
    return result


def decoded_content(message):
    try:
        return json.loads(message.get("content", ""))
    except (ValueError, TypeError):
        return None


def source_oracle(source):
    """Derive source expectations independently, before looking at the OCEL graph."""
    graph = {name: [] for name in SECTIONS}
    business, provenance_counts, simulations = set(), Counter(), set()
    for simulation in source["simulations"]:
        sid = simulation["id"]
        require(sid not in simulations, f"Duplicate source simulation {sid}")
        simulations.add(sid)
        messages = simulation["messages"]
        require(all(m.get("role") in {"assistant", "user", "tool"} for m in messages),
                f"Unsupported source role in {sid}")
        response_positions = [i for i, m in enumerate(messages)
                              if m["role"] == "assistant" and isinstance(m.get("raw_data"), dict)]
        require(bool(response_positions), f"No provider-backed Response in {sid}")
        suffix = messages[response_positions[-1] + 1:]
        require(len(suffix) == 1 and suffix[0]["role"] == "user",
                f"Expected one terminal user input in {sid}")
        call_lookup = {}
        previous = -1
        for ordinal, position in enumerate(response_positions, 1):
            message = messages[position]
            base = {"simulation_id": sid, "message_index": position}
            inputs = []
            for index in range(previous + 1, position):
                item = messages[index]
                if index == 0 and item["role"] == "assistant" and not isinstance(item.get("raw_data"), dict):
                    require(not item.get("tool_calls"), "Seeded greeting has action requests")
                    continue
                require(item["role"] in ("user", "tool"), f"Unclassified input message {sid}/{index}")
                kind = "Instruction" if item["role"] == "user" else "ActionResult"
                if kind == "ActionResult":
                    require(item["id"] in call_lookup and call_lookup[item["id"]]["message_index"] == previous,
                            f"Input result not from preceding Response {sid}/{index}")
                inputs.append({"type": kind, "simulation_id": sid, "message_index": index,
                               "message": deepcopy(item)})
                if kind == "Instruction":
                    graph["instructions"].append({"simulation_id": sid, "message_index": index,
                                                  "message": deepcopy(item)})
            require(inputs and (all(i["type"] == "ActionResult" for i in inputs)
                                or len(inputs) == 1 and inputs[0]["type"] == "Instruction"),
                    f"Input block violates pinned retail profile {sid}/{position}")
            graph["prompts"].append({**base, "input_message_indices": [i["message_index"] for i in inputs],
                                     "capture_completeness": "partial", "membership_basis": "transcript_alternation",
                                     "capture_scope": "newly_visible_input", "input_constituents": inputs})
            next_position = response_positions[ordinal] if ordinal < len(response_positions) else None
            graph["turns"].append({**base, "turn_index": ordinal, "admission_basis": "transcript_alternation",
                                   "prompt": base.copy(), "response": base.copy(),
                                   "next_turn": {"simulation_id": sid, "message_index": next_position}
                                   if next_position is not None else None})
            graph["responses"].append({**base, "message": deepcopy(message)})
            previous = position
            for ci, call in enumerate(message.get("tool_calls") or []):
                require(call["id"] not in call_lookup, f"Duplicate scoped call ID {sid}/{call['id']}")
                identity = {**base, "call_index": ci}
                call_lookup[call["id"]] = identity
                target_ids = sorted(identities(call["arguments"]))
                business.update((sid, kind, bid) for kind, bid in target_ids)
                graph["requests"].append({**identity, "call": deepcopy(call), "targets": target_ids})
        result_ids = set()
        for position, message in enumerate(messages):
            provenance_counts[message["role"]] += 1
            if message["role"] == "assistant" and not isinstance(message.get("raw_data"), dict):
                provenance_counts["assistant_without_provider_response"] += 1
                require(position == 0 and not message.get("tool_calls"), "Only initial seeded greeting may lack provider evidence")
            if message["role"] != "tool":
                continue
            require(message["id"] in call_lookup, f"Unmatched source result {sid}/{message['id']}")
            require(message["id"] not in result_ids, f"Duplicate source result {sid}/{message['id']}")
            result_ids.add(message["id"])
            described_ids = sorted(identities(decoded_content(message)))
            business.update((sid, kind, bid) for kind, bid in described_ids)
            graph["results"].append({"simulation_id": sid, "message_index": position, "message": deepcopy(message),
                                     "request": call_lookup[message["id"]], "describes": described_ids})
        require(result_ids == set(call_lookup), f"Source requests/results are not one-to-one in {sid}")
    graph["process_objects"] = list(business)
    return normalize(graph), dict(provenance_counts)


def normalize(graph):
    # JSON normalization also removes tuple/list representation differences.
    result = json.loads(canonical(graph))
    for name in SECTIONS[:-1]:
        result[name].sort(key=lambda row: (row["simulation_id"], row["message_index"], row.get("call_index", -1)))
    result["process_objects"].sort()
    return result


def reconstruct(ocel):
    objects = {obj["id"]: obj for obj in ocel["objects"]}
    require(len(objects) == len(ocel["objects"]), "Duplicate OCEL object ID")
    payload, outgoing, incoming = {}, defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    identities_seen = set()
    for oid, obj in objects.items():
        require(obj["type"] in CLASSES, f"Unevidenced object class {obj['type']}")
        attrs = [a for a in obj.get("attributes", []) if a["name"] == "payload"]
        require(len(attrs) == 1 and isinstance(attrs[0]["value"], str), f"Immutable JSON payload required for {oid}")
        payload[oid] = json.loads(attrs[0]["value"])
        p = payload[oid]
        require(isinstance(p, dict) and isinstance(p.get("simulation_id"), str), f"Missing simulation scope {oid}")
        require(set(p) == PAYLOAD_KEYS[obj["type"]],
                f"Undeclared payload keys for {oid}: {sorted(set(p) ^ PAYLOAD_KEYS[obj['type']])}")
        if obj["type"] == "ProcessObject":
            identity = (obj["type"], p["simulation_id"], p["kind"], p["business_id"])
        else:
            require(type(p.get("message_index")) is int, f"Missing source position {oid}")
            identity = (obj["type"], p["simulation_id"], p["message_index"], p.get("call_index"))
        require(identity not in identities_seen, f"Duplicate source identity {identity}")
        identities_seen.add(identity)
    for oid, obj in objects.items():
        seen = set()
        for rel in obj.get("relationships", []):
            target, qualifier = rel["objectId"], rel["qualifier"]
            require(target in objects, f"Dangling relation {oid}/{qualifier}/{target}")
            require(qualifier in RELATIONS, f"Unsupported relation {qualifier}")
            require((obj["type"], objects[target]["type"]) == RELATIONS[qualifier], f"Domain/range mismatch {qualifier}")
            require(payload[oid]["simulation_id"] == payload[target]["simulation_id"], f"Cross-simulation relation {oid}/{qualifier}/{target}")
            require((target, qualifier) not in seen, f"Duplicate relation {oid}/{qualifier}/{target}")
            seen.add((target, qualifier))
            outgoing[oid][qualifier].append(target)
            incoming[target][qualifier].append(oid)

    def one(values, description):
        require(len(values) == 1, f"Exactly one {description} required; got {len(values)}")
        return values[0]

    def business_links(oid, qualifier):
        return sorted((payload[target]["kind"], payload[target]["business_id"]) for target in outgoing[oid][qualifier])

    graph = {name: [] for name in SECTIONS}
    responses, requests, results, business = [graph[name] for name in ("responses", "requests", "results", "process_objects")]
    response_order = defaultdict(list)
    input_by_sim = defaultdict(list)
    for oid, obj in objects.items():
        if obj["type"] in ("Instruction", "ActionResult"):
            input_by_sim[payload[oid]["simulation_id"]].append(oid)
        if obj["type"] == "Response":
            response_order[payload[oid]["simulation_id"]].append(oid)
    for ids in response_order.values():
        ids.sort(key=lambda oid: payload[oid]["message_index"])
    response_slot = {oid: (i, ids) for ids in response_order.values() for i, oid in enumerate(ids)}

    def identity(oid):
        return {key: payload[oid][key] for key in ("simulation_id", "message_index")}

    def turn_for(response_id):
        return one(incoming[response_id]["hasResponse"], f"Turn owner of {response_id}")

    for oid, obj in objects.items():
        kind, p = obj["type"], payload[oid]
        sid = p["simulation_id"]
        if kind == "Turn":
            prompt = one(outgoing[oid]["hasPrompt"], f"Prompt of {oid}")
            response = one(outgoing[oid]["hasResponse"], f"Response of {oid}")
            ordinal, siblings = response_slot[response]
            require(p.get("admission_basis") == "transcript_alternation", f"Wrong Turn admission basis {oid}")
            require(type(p.get("turn_index")) is int and p["turn_index"] == ordinal + 1, f"Wrong Turn ordinal {oid}")
            require(p["message_index"] == payload[response]["message_index"] == payload[prompt]["message_index"],
                    f"Wrong temporal Turn ownership {oid}")
            expected_next = [turn_for(siblings[ordinal + 1])] if ordinal + 1 < len(siblings) else []
            require(outgoing[oid]["hasNextTurn"] == expected_next, f"Nonadjacent or missing Turn continuation {oid}")
            expected_previous = [turn_for(siblings[ordinal - 1])] if ordinal else []
            require(incoming[oid]["hasNextTurn"] == expected_previous, f"Wrong preceding Turn {oid}")
            graph["turns"].append({**deepcopy(p), "prompt": identity(prompt), "response": identity(response),
                                   "next_turn": identity(expected_next[0]) if expected_next else None})
        elif kind == "Prompt":
            turn = one(incoming[oid]["hasPrompt"], f"Turn owner of {oid}")
            response = one(outgoing[turn]["hasResponse"], f"Response of {turn}")
            ordinal, siblings = response_slot[response]
            lower = payload[siblings[ordinal - 1]]["message_index"] if ordinal else -1
            upper = payload[response]["message_index"]
            require(p["message_index"] == upper, f"Wrong Prompt temporal owner {oid}")
            require(p.get("capture_completeness") == "partial", f"Prompt completeness overclaim {oid}")
            require(p.get("membership_basis") == "transcript_alternation" and p.get("capture_scope") == "newly_visible_input",
                    f"Wrong Prompt admission scope {oid}")
            members = outgoing[oid]["hasInstruction"] + outgoing[oid]["hasActionResult"]
            members.sort(key=lambda item: payload[item]["message_index"])
            positions = [payload[item]["message_index"] for item in members]
            require(len(set(positions)) == len(positions), f"Duplicate input source position {oid}")
            require(all(lower < i < upper for i in positions), f"Input outside adjacent transcript window {oid}")
            require(members and (all(objects[item]["type"] == "ActionResult" for item in members)
                                 or len(members) == 1 and objects[members[0]]["type"] == "Instruction"),
                    f"Input block violates pinned retail profile {oid}")
            require(p.get("input_message_indices") == positions, f"Prompt input order or composition mismatch {oid}")
            expected_members = {item for item in input_by_sim[sid]
                                if lower < payload[item]["message_index"] < upper}
            require(set(members) == expected_members, f"Incomplete Prompt input membership {oid}")
            for member in outgoing[oid]["hasActionResult"]:
                request = one(outgoing[member]["resultOf"], f"request correspondence of {member}")
                require(payload[request]["message_index"] == lower,
                        f"Input result not from preceding Response {oid}")
            constituents = [{"type": objects[item]["type"], **identity(item), "message": deepcopy(payload[item]["message"])}
                            for item in members]
            graph["prompts"].append({**deepcopy(p), "input_constituents": constituents})
        elif kind == "Instruction":
            one(incoming[oid]["hasInstruction"], f"Prompt owner of {oid}")
            require(p.get("message", {}).get("role") == "user", f"Instruction lacks visible user input {oid}")
            graph["instructions"].append(deepcopy(p))
        elif kind == "Response":
            turn_for(oid)
            message = p["message"]
            require(message["role"] == "assistant" and isinstance(message.get("raw_data"), dict), f"Response lacks provider evidence {oid}")
            actual_calls = sorted((payload[target]["call_index"], payload[target]["call"])
                                  for target in outgoing[oid]["hasActionRequest"])
            expected_calls = list(enumerate(message.get("tool_calls") or []))
            require(actual_calls == expected_calls, f"Response action ownership or call order mismatch {oid}")
            responses.append(deepcopy(p))
        elif kind == "ActionRequest":
            parent = one(incoming[oid]["hasActionRequest"], f"Response owner of {oid}")
            require(type(p.get("call_index")) is int and p["call_index"] >= 0, f"Missing call ordinal {oid}")
            require(p["message_index"] == payload[parent]["message_index"], f"Request has wrong Response position {oid}")
            require(isinstance(p.get("call"), dict), f"Missing exact call {oid}")
            requests.append({**deepcopy(p), "targets": business_links(oid, "targetsObject")})
        elif kind == "ActionResult":
            request = one(outgoing[oid]["resultOf"], f"request correspondence of {oid}")
            q = payload[request]
            require(p["message"]["role"] == "tool" and p["message"]["id"] == q["call"]["id"], f"Result/call ID mismatch {oid}")
            require(p["message_index"] > q["message_index"], f"Result precedes request {oid}")
            results.append({**deepcopy(p),
                            "request": {key: q[key] for key in ("simulation_id", "message_index", "call_index")},
                            "describes": business_links(oid, "describesObject")})
        elif kind == "ProcessObject":
            require(p["kind"] in set(IDENTITY_FIELDS.values()) and isinstance(p["business_id"], str) and p["business_id"], f"Invalid business identity {oid}")
            require(incoming[oid]["targetsObject"] or incoming[oid]["describesObject"], f"Unevidenced ProcessObject {oid}")
            business.append((sid, p["kind"], p["business_id"]))
    graph = normalize(graph)
    require(len({(r["simulation_id"], r["call"]["id"]) for r in graph["requests"]}) == len(graph["requests"]), "Duplicate scoped request identity")
    return graph


def compare(recovered, expected):
    sections = {}
    for name in SECTIONS:
        sections[name] = {"passed": recovered[name] == expected[name], "recovered": len(recovered[name]),
                          "expected": len(expected[name]), "recovered_sha256": digest(recovered[name]),
                          "expected_sha256": digest(expected[name])}
    return {"passed": all(row["passed"] for row in sections.values()), "sections": sections}


def event_checks(ocel):
    """Check evidence-linked event incidence, including the PM4Py retention links."""
    objects = {o["id"]: o for o in ocel["objects"]}
    payload = {oid: json.loads(next(a["value"] for a in obj["attributes"] if a["name"] == "payload")) for oid, obj in objects.items()}
    expected = {}
    turns_by_response = defaultdict(list)
    for turn in objects.values():
        if turn["type"] == "Turn":
            for rel in turn["relationships"]:
                if rel["qualifier"] == "hasResponse":
                    turns_by_response[rel["objectId"]].append(turn)
    for oid, obj in objects.items():
        if obj["type"] == "Response":
            relations = {(oid, "response")}
            for rel in obj["relationships"]:
                request = rel["objectId"]
                relations.add((request, "request"))
                relations.update((r["objectId"], "requestedObject") for r in objects[request]["relationships"] if r["qualifier"] == "targetsObject")
            turns = turns_by_response[oid]
            require(len(turns) == 1, f"Exactly one event Turn owner required {oid}")
            turn = turns[0]
            prompts = [r["objectId"] for r in turn["relationships"] if r["qualifier"] == "hasPrompt"]
            require(len(prompts) == 1, f"Exactly one event Prompt owner required {oid}")
            prompt = prompts[0]
            relations.update(((turn["id"], "turn"), (prompt, "prompt")))
            relations.update((r["objectId"], "instruction" if r["qualifier"] == "hasInstruction" else "inputResult")
                             for r in objects[prompt]["relationships"] if r["qualifier"] in ("hasInstruction", "hasActionResult"))
            expected[oid] = ("Response.Recorded", relations)
        elif obj["type"] == "ActionResult":
            relations = {(oid, "result")}
            relations.update((r["objectId"], "request" if r["qualifier"] == "resultOf" else "describedObject") for r in obj["relationships"])
            expected[oid] = ("ActionResult.Recorded", relations)
    seen = set()
    event_ids = set()
    for event in ocel["events"]:
        require(event["id"] not in event_ids, f"Duplicate event identity {event['id']}")
        event_ids.add(event["id"])
        rels = [(r["objectId"], r["qualifier"]) for r in event["relationships"]]
        require(len(rels) == len(set(rels)), f"Duplicate event incidence {event['id']}")
        require(all(oid in objects for oid, _ in rels), f"Dangling event incidence {event['id']}")
        owners = [oid for oid, qualifier in rels if qualifier in ("response", "result")]
        require(len(owners) == 1, f"Exactly one evidence owner required {event['id']}")
        owner = owners[0]
        require(owner in expected and owner not in seen, f"Unexpected/duplicate occurrence {event['id']}")
        seen.add(owner)
        require((event["type"], set(rels)) == expected[owner], f"Wrong event incidence {event['id']}")
        attrs = [a for a in event.get("attributes", []) if a["name"] == "source_position"]
        require(len(attrs) == 1, f"Missing raw source-clock provenance {event['id']}")
        provenance = json.loads(attrs[0]["value"])
        p = payload[owner]
        require(provenance == {"simulation_id": p["simulation_id"], "message_index": p["message_index"],
                               "source_timestamp": p["message"]["timestamp"]}, f"Wrong source position {event['id']}")
        # This normalization is an analysis clock, not a recovered true timezone.
        source_clock = datetime.fromisoformat(p["message"]["timestamp"]).replace(tzinfo=timezone.utc)
        event_clock = datetime.fromisoformat(event["time"].replace("Z", "+00:00"))
        require(event_clock == source_clock, f"Wrong source-clock normalization {event['id']}")
    require(seen == set(expected), "Missing source-evidenced event occurrences")
    return {"passed": True, "events": len(seen), "clock_scope": "Naive source timestamps assigned UTC only as an explicit analysis-clock convention; no true timezone or execution timing inferred."}


def native_ocel(imported):
    """Read only actual PM4Py dataframes; no original JSON fallback."""
    objects = {}
    for row in imported.objects.to_dict("records"):
        objects[row["ocel:oid"]] = {"id": row["ocel:oid"], "type": row["ocel:type"],
                                     "attributes": [{"name": "payload", "value": row["payload"], "time": "1970-01-01T00:00:00Z"}],
                                     "relationships": []}
    require(len(imported.object_changes) == 0, "Unexpected state transitions in partial evidence profile")
    for row in imported.o2o.to_dict("records"):
        objects[row["ocel:oid"]]["relationships"].append({"objectId": row["ocel:oid_2"], "qualifier": row["ocel:qualifier"]})
    events = {}
    for row in imported.events.to_dict("records"):
        stamp = row["ocel:timestamp"].to_pydatetime().isoformat()
        events[row["ocel:eid"]] = {"id": row["ocel:eid"], "type": row["ocel:activity"], "time": stamp,
                                   "attributes": [{"name": "source_position", "value": row["source_position"]}], "relationships": []}
    for row in imported.relations.to_dict("records"):
        events[row["ocel:eid"]]["relationships"].append({"objectId": row["ocel:oid"], "qualifier": row["ocel:qualifier"]})
    return {"objects": list(objects.values()), "events": list(events.values())}


def transport_check(source, native):
    def graph(ocel):
        return {
            "objects": Counter((o["id"], o["type"], next(a["value"] for a in o["attributes"] if a["name"] == "payload")) for o in ocel["objects"]),
            "events": Counter((e["id"], e["type"]) for e in ocel["events"]),
            "o2o": Counter((o["id"], r["objectId"], r["qualifier"]) for o in ocel["objects"] for r in o["relationships"]),
            "e2o": Counter((e["id"], r["objectId"], r["qualifier"]) for e in ocel["events"] for r in e["relationships"]),
        }
    a, b = graph(source), graph(native)
    sections = {name: {"passed": a[name] == b[name], "source_count": a[name].total(), "native_count": b[name].total(),
                       "missing": (a[name] - b[name]).total(), "extra": (b[name] - a[name]).total()} for name in a}
    return {"passed": all(row["passed"] for row in sections.values()), "sections": sections,
            "scope": "Object payloads and typed identities; O2O/E2O endpoints, qualifiers and multiplicity; event type/ID. Event timestamps/provenance checked separately. Initial object attribute timestamps are not claimed lossless."}


def mutation_checks(ocel, oracle):
    rows = []
    mutations = ("delete_hasActionRequest", "swap_resultOf_across_simulations", "delete_referenced_object",
                 "delete_targetsObject", "alter_result_payload", "delete_event_incidence",
                 "wrong_temporal_prompt_owner", "future_result_in_prompt", "swap_prompt_input_order",
                 "delete_hasNextTurn", "prompt_completeness_overclaim")
    for mutation in mutations:
        changed = deepcopy(ocel)
        objects = changed["objects"]
        applied = False
        if mutation == "delete_hasActionRequest":
            for obj in objects:
                index = next((i for i, r in enumerate(obj["relationships"]) if r["qualifier"] == "hasActionRequest"), None)
                if index is not None:
                    del obj["relationships"][index]
                    applied = True
                    break
        elif mutation == "swap_resultOf_across_simulations":
            result = next((o for o in objects if o["type"] == "ActionResult"), None)
            if result:
                p = json.loads(result["attributes"][0]["value"])
                other = next((o for o in objects if o["type"] == "ActionRequest" and json.loads(o["attributes"][0]["value"])["simulation_id"] != p["simulation_id"]), None)
                if other:
                    next(r for r in result["relationships"] if r["qualifier"] == "resultOf")["objectId"] = other["id"]
                    applied = True
        elif mutation == "delete_referenced_object":
            target = next((r["objectId"] for o in objects for r in o["relationships"]), None)
            if target:
                objects[:] = [o for o in objects if o["id"] != target]
                applied = True
        elif mutation == "delete_targetsObject":
            for obj in objects:
                index = next((i for i, r in enumerate(obj["relationships"]) if r["qualifier"] == "targetsObject"), None)
                if index is not None:
                    del obj["relationships"][index]
                    applied = True
                    break
        elif mutation == "alter_result_payload":
            obj = next((o for o in objects if o["type"] == "ActionResult"), None)
            if obj:
                attr = next(a for a in obj["attributes"] if a["name"] == "payload")
                p = json.loads(attr["value"])
                p["message"]["content"] = "tampered"
                attr["value"] = canonical(p)
                applied = True
        elif mutation == "delete_event_incidence":
            event = next((e for e in changed["events"] if len(e["relationships"]) > 1), None)
            if event:
                event["relationships"].pop()
                applied = True
        else:
            payloads = {o["id"]: json.loads(next(a["value"] for a in o["attributes"] if a["name"] == "payload")) for o in objects}
            if mutation == "wrong_temporal_prompt_owner":
                for turn in (o for o in objects if o["type"] == "Turn"):
                    p = payloads[turn["id"]]
                    other = next((o for o in objects if o["type"] == "Prompt"
                                  and payloads[o["id"]]["simulation_id"] == p["simulation_id"]
                                  and payloads[o["id"]]["message_index"] != p["message_index"]), None)
                    if other:
                        next(r for r in turn["relationships"] if r["qualifier"] == "hasPrompt")["objectId"] = other["id"]
                        applied = True
                        break
            elif mutation == "future_result_in_prompt":
                for prompt in (o for o in objects if o["type"] == "Prompt"):
                    p = payloads[prompt["id"]]
                    future = next((o for o in objects if o["type"] == "ActionResult"
                                   and payloads[o["id"]]["simulation_id"] == p["simulation_id"]
                                   and payloads[o["id"]]["message_index"] > p["message_index"]), None)
                    if future:
                        prompt["relationships"].append({"objectId": future["id"], "qualifier": "hasActionResult"})
                        applied = True
                        break
            elif mutation in ("swap_prompt_input_order", "prompt_completeness_overclaim"):
                prompt = next((o for o in objects if o["type"] == "Prompt" and
                               (mutation == "prompt_completeness_overclaim" or len(payloads[o["id"]]["input_message_indices"]) > 1)), None)
                if prompt:
                    p = payloads[prompt["id"]]
                    if mutation == "swap_prompt_input_order":
                        p["input_message_indices"][0], p["input_message_indices"][1] = p["input_message_indices"][1], p["input_message_indices"][0]
                    else:
                        p["capture_completeness"] = "complete"
                    next(a for a in prompt["attributes"] if a["name"] == "payload")["value"] = canonical(p)
                    applied = True
            elif mutation == "delete_hasNextTurn":
                for obj in objects:
                    index = next((i for i, r in enumerate(obj["relationships"]) if r["qualifier"] == "hasNextTurn"), None)
                    if index is not None:
                        del obj["relationships"][index]
                        applied = True
                        break
        detected, error = False, None
        if applied:
            try:
                recovered = reconstruct(changed)
                event_checks(changed)
                detected = not compare(recovered, oracle)["passed"]
            except (VerificationError, KeyError, TypeError, ValueError) as exc:
                detected, error = True, str(exc)
        rows.append({"mutation": mutation, "applied": applied, "detected": detected, "error": error})
    return {"passed": all(r["applied"] and r["detected"] for r in rows), "checks": rows,
            "scope": "Eleven verification fault injections into in-memory copies; no model ablations or source edits."}


def verify(source_path: Path, ocel_path: Path, output_path: Path | None = None):
    source_raw = source_path.read_bytes()
    require(hashlib.sha256(source_raw).hexdigest() == PINNED_SOURCE_SHA256,
            "Source bytes differ from the pinned retail corpus")
    import pm4py
    from jsonschema import Draft7Validator, FormatChecker
    source, ocel = json.loads(source_raw), json.loads(ocel_path.read_text())
    schema = Path(__file__).parents[1] / "freight_round1" / "ocel20-schema-json.json"
    errors = list(Draft7Validator(json.loads(schema.read_text()), format_checker=FormatChecker()).iter_errors(ocel))
    oracle, provenance_counts = source_oracle(source)
    recovered = reconstruct(ocel)
    imported = pm4py.read_ocel2_json(str(ocel_path))
    native = native_ocel(imported)
    native_recovered = reconstruct(native)
    model = pm4py.discover_ocdfg(imported)
    ocdfg_edges = []
    for kind, edges in model.get("edges", {}).get("event_couples", {}).items():
        for (left, right), couples in edges.items():
            ocdfg_edges.append({"object_type": kind, "source": left, "target": right, "event_couples": len(couples)})
    calls_per_response = Counter(len(row["message"].get("tool_calls") or []) for row in recovered["responses"])
    calls_by_sim = Counter(row["simulation_id"] for row in recovered["requests"])
    report = {
        "profile": "tau-retail-transcript-alternation-partial-input-v2",
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "ocel_sha256": hashlib.sha256(ocel_path.read_bytes()).hexdigest(),
        "schema": {"passed": not errors, "sha256": hashlib.sha256(schema.read_bytes()).hexdigest(),
                   "errors": [{"path": list(e.path), "message": e.message} for e in errors[:10]]},
        "source_counts": provenance_counts,
        "source_simulations": len(source["simulations"]),
        "source_tasks": len({s["task_id"] for s in source["simulations"]}),
        "object_counts": dict(Counter(o["type"] for o in ocel["objects"])),
        "event_counts": dict(Counter(e["type"] for e in ocel["events"])),
        "o2o_counts": dict(Counter(r["qualifier"] for o in ocel["objects"] for r in o["relationships"])),
        "e2o_counts": dict(Counter(r["qualifier"] for e in ocel["events"] for r in e["relationships"])),
        "json_reconstruction": compare(recovered, oracle),
        "json_events": event_checks(ocel),
        "pm4py": {"version": pm4py.__version__, "ingestion_passed": True,
                   "transport": transport_check(ocel, native),
                   "native_table_reconstruction": compare(native_recovered, oracle),
                   "native_events": event_checks(native),
                   "ocdfg_discovery_passed": True, "ocdfg_edges": sorted(ocdfg_edges, key=canonical),
                   "ocdfg_scope": "Descriptive directly-follows associations under object incidence, not inferred causal or complete agent-loop structure."},
        "query_checks": {"responses_with_multiple_requests": sum(n for k, n in calls_per_response.items() if k > 1),
                         "requests_per_response_histogram": dict(sorted(calls_per_response.items())),
                         "simulations_with_requests": len(calls_by_sim),
                         "result_request_joins": len(recovered["results"]),
                         "observed_business_identities": len(recovered["process_objects"])},
        "mutations": mutation_checks(ocel, oracle),
        "coverage": {"full_nine_class_ontology_capture": False,
                     "unavailable_classes": ["History", "Execution"],
                     "scope": "Source-evidenced Response/action/business fragment plus transcript-alternation Turn ownership and partially recorded Prompt inputs. Ordered visible user/tool blocks are linked to the next provider-backed Response; their membership is a declared mapping convention, not proof of complete provider input.",
                     "excluded": "Initial seeded greetings and terminal input blocks without a subsequent provider-backed Response remain outside completed Turns. Complete provider requests, hidden instructions, history selection, true timezones, execution lifecycles, database snapshots and business state changes are not reconstructed."},
    }
    report["passed"] = (report["schema"]["passed"] and report["json_reconstruction"]["passed"] and report["json_events"]["passed"]
                        and report["pm4py"]["transport"]["passed"] and report["pm4py"]["native_table_reconstruction"]["passed"]
                        and report["pm4py"]["native_events"]["passed"] and report["mutations"]["passed"])
    if output_path:
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ocel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.source, args.ocel, args.output)
    print(json.dumps({"passed": result["passed"], "output": str(args.output), "objects": result["object_counts"], "events": result["event_counts"]}, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
