"""Query the evidenced external-trace graph using OCEL objects and relations only.

The original tau-bench source is deliberately not an input. Explicit Turn and
Prompt relations apply the single-agent transcript-alternation profile. Message
positions do not assert causation, parallel execution, or business-state changes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


SIGNATURES = {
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
ORDER_ACTION_NAMES = {
    "modify_pending_order_address", "modify_pending_order_items",
    "modify_pending_order_payment", "cancel_pending_order",
    "return_delivered_order_items", "exchange_delivered_order_items",
}


def query(path: Path) -> dict:
    raw = path.read_bytes()
    log = json.loads(raw)
    objects = {obj["id"]: obj for obj in log["objects"]}
    if len(objects) != len(log["objects"]):
        raise ValueError("Duplicate OCEL object IDs")
    payloads = {}
    outgoing = defaultdict(lambda: defaultdict(list))
    incoming = defaultdict(lambda: defaultdict(list))
    relation_counts = Counter()
    errors = []
    for oid, obj in objects.items():
        attrs = [a for a in obj.get("attributes", []) if a["name"] == "payload"]
        if len(attrs) != 1:
            raise ValueError(f"Expected exactly one evidence payload: {oid}")
        payloads[oid] = json.loads(attrs[0]["value"])
        seen = set()
        for rel in obj.get("relationships", []):
            qualifier, target = rel["qualifier"], rel["objectId"]
            if (qualifier, target) in seen:
                errors.append(f"duplicate edge: {oid} {qualifier} {target}")
            seen.add((qualifier, target))
            relation_counts[qualifier] += 1
            outgoing[oid][qualifier].append(target)
            incoming[target][qualifier].append(oid)
            if target not in objects:
                errors.append(f"dangling edge: {oid} {qualifier} {target}")
            elif qualifier not in SIGNATURES:
                errors.append(f"unexpected qualifier: {qualifier}")
            elif (obj["type"], objects[target]["type"]) != SIGNATURES[qualifier]:
                errors.append(f"invalid domain/range: {oid} {qualifier} {target}")
    for oid in objects:
        for qualifier, targets in outgoing[oid].items():
            for target in targets:
                if target in payloads and (
                    payloads[oid]["simulation_id"] != payloads[target]["simulation_id"]
                ):
                    errors.append(f"cross-simulation edge: {oid} {qualifier} {target}")

    by_type = defaultdict(list)
    for oid, obj in objects.items():
        by_type[obj["type"]].append(oid)
    for req in by_type["ActionRequest"]:
        if len(incoming[req]["hasActionRequest"]) != 1:
            errors.append(f"request does not have one Response owner: {req}")
    for result in by_type["ActionResult"]:
        if len(outgoing[result]["resultOf"]) != 1:
            errors.append(f"result does not name one request: {result}")
        if len(incoming[result]["hasActionResult"]) != 1:
            errors.append(f"result does not belong to one partial Prompt: {result}")
    for turn in by_type["Turn"]:
        for qualifier in ("hasPrompt", "hasResponse"):
            if len(outgoing[turn][qualifier]) != 1:
                errors.append(f"Turn requires exactly one {qualifier}: {turn}")
    for typ, qualifier in (("Prompt", "hasPrompt"), ("Response", "hasResponse"),
                           ("Instruction", "hasInstruction")):
        for oid in by_type[typ]:
            if len(incoming[oid][qualifier]) != 1:
                errors.append(f"expected one {qualifier} owner: {oid}")

    event_ids = set()
    record_counts = Counter()
    for event in log["events"]:
        if event["id"] in event_ids:
            errors.append(f"duplicate event: {event['id']}")
        event_ids.add(event["id"])
        for rel in event.get("relationships", []):
            target = rel["objectId"]
            if target not in objects:
                errors.append(f"dangling event-object edge: {event['id']} {target}")
            elif (event["type"], objects[target]["type"]) in {
                ("Response.Recorded", "Response"),
                ("ActionResult.Recorded", "ActionResult"),
            }:
                record_counts[target] += 1
    for typ in ("Response", "ActionResult"):
        for oid in by_type[typ]:
            if record_counts[oid] != 1:
                errors.append(f"expected exactly one record event for {oid}")
    if errors:
        raise ValueError("OCEL graph audit failed: " + "; ".join(errors[:20]))

    # All correspondence below traverses explicit O2O edges. Payloads supply
    # labels and observation order, never substitute for a missing graph edge.
    request_owner = {
        req: incoming[req]["hasActionRequest"][0]
        for req in by_type["ActionRequest"]
    }
    response_turn = {response: incoming[response]["hasResponse"][0]
                     for response in by_type["Response"]}
    prompt_turn = {prompt: incoming[prompt]["hasPrompt"][0]
                   for prompt in by_type["Prompt"]}
    turn_prompt = {turn: outgoing[turn]["hasPrompt"][0] for turn in by_type["Turn"]}
    turns_by_simulation = defaultdict(list)
    for turn in by_type["Turn"]:
        turns_by_simulation[payloads[turn]["simulation_id"]].append(turn)
    prompt_block_sizes, prompt_block_kinds = Counter(), Counter()
    for turns in turns_by_simulation.values():
        turns.sort(key=lambda oid: payloads[oid]["message_index"])
        previous_response_position = -1
        for ordinal, turn in enumerate(turns, start=1):
            tp = payloads[turn]
            prompt = turn_prompt[turn]
            pp = payloads[prompt]
            response = outgoing[turn]["hasResponse"][0]
            position = payloads[response]["message_index"]
            if (tp.get("turn_index") != ordinal or tp.get("admission_basis") != "transcript_alternation"
                    or tp["message_index"] != position or pp["message_index"] != position):
                errors.append(f"invalid Turn/Prompt alignment: {turn}")
            if (pp.get("capture_completeness"), pp.get("membership_basis"), pp.get("capture_scope")) != (
                    "partial", "transcript_alternation", "newly_visible_input"):
                errors.append(f"invalid partial Prompt evidence contract: {prompt}")
            expected_next = turns[ordinal:ordinal + 1]
            if outgoing[turn]["hasNextTurn"] != expected_next:
                errors.append(f"noncontiguous next-Turn chain: {turn}")
            expected_previous = turns[ordinal - 2:ordinal - 1] if ordinal > 1 else []
            if incoming[turn]["hasNextTurn"] != expected_previous:
                errors.append(f"invalid previous-Turn incidence: {turn}")
            instructions = outgoing[prompt]["hasInstruction"]
            results = outgoing[prompt]["hasActionResult"]
            inputs = instructions + results
            positions = sorted(payloads[oid]["message_index"] for oid in inputs)
            if (not positions or len(positions) != len(set(positions))
                    or pp.get("input_message_indices") != positions
                    or not all(previous_response_position < p < position for p in positions)):
                errors.append(f"invalid ordered input composition: {prompt}")
            if not ((len(instructions) == 1 and not results) or (results and not instructions)):
                errors.append(f"unsupported input-block profile: {prompt}")
            for instruction in instructions:
                if payloads[instruction]["message"].get("role") != "user":
                    errors.append(f"non-user Instruction in transcript profile: {instruction}")
            prompt_block_sizes[len(inputs)] += 1
            prompt_block_kinds["user" if instructions else "tool_results"] += 1
            previous_response_position = position

    result_admissions = []
    for result in by_type["ActionResult"]:
        request = outgoing[result]["resultOf"][0]
        source_response = request_owner[request]
        source_turn = response_turn[source_response]
        prompt = incoming[result]["hasActionResult"][0]
        destination_turn = prompt_turn[prompt]
        if outgoing[source_turn]["hasNextTurn"] != [destination_turn]:
            errors.append(f"result not admitted by the immediate next Turn: {result}")
        if not payloads[source_response]["message_index"] < payloads[result]["message_index"] < payloads[prompt]["message_index"]:
            errors.append(f"invalid request/result/input order: {result}")
        result_admissions.append({
            "source_turn_id": source_turn, "source_response_id": source_response,
            "request_id": request, "result_id": result, "prompt_id": prompt,
            "destination_turn_id": destination_turn,
            "source_turn_index": payloads[source_turn]["turn_index"],
            "destination_turn_index": payloads[destination_turn]["turn_index"],
        })
    if errors:
        raise ValueError("OCEL temporal graph audit failed: " + "; ".join(errors[:20]))
    request_result_histogram = Counter(
        len(incoming[req]["resultOf"]) for req in by_type["ActionRequest"]
    )
    response_request_histogram = Counter(
        len(outgoing[response]["hasActionRequest"])
        for response in by_type["Response"]
    )
    object_responses = {}
    object_requests = {}
    described_responses = {}
    for oid in by_type["ProcessObject"]:
        reqs = incoming[oid]["targetsObject"]
        object_requests[oid] = reqs
        object_responses[oid] = {request_owner[req] for req in reqs}
        described_responses[oid] = {
            request_owner[outgoing[result]["resultOf"][0]]
            for result in incoming[oid]["describesObject"]
        }
    response_object_counts = []
    for response in by_type["Response"]:
        response_object_counts.append(len({
            target
            for req in outgoing[response]["hasActionRequest"]
            for target in outgoing[req]["targetsObject"]
        }))

    order_ids = [oid for oid in by_type["ProcessObject"]
                 if payloads[oid]["kind"] == "Order"]

    def request_order(req):
        p = payloads[req]
        return p["message_index"], p["call_index"], req

    candidates = []
    for oid in order_ids:
        reqs = sorted(object_requests[oid], key=request_order)
        lookups = [req for req in reqs
                   if payloads[req]["call"]["name"] == "get_order_details"]
        actions = [req for req in reqs
                   if payloads[req]["call"]["name"] in ORDER_ACTION_NAMES]
        if any(payloads[left]["message_index"] < payloads[right]["message_index"]
               for left in lookups for right in actions):
            candidates.append((oid, reqs))
    candidates.sort(key=lambda pair: (
        -len(object_responses[pair[0]]), -len(pair[1]), pair[0]
    ))

    def result_summary(rid):
        p = payloads[rid]
        message = p["message"]
        content = message.get("content")
        try:
            data = json.loads(content) if isinstance(content, str) else content
        except (ValueError, TypeError):
            data = None
        return {
            "id": rid,
            "message_index": p["message_index"],
            "admitted_prompt_id": incoming[rid]["hasActionResult"][0],
            "admitted_turn_id": prompt_turn[incoming[rid]["hasActionResult"][0]],
            "admitted_turn_index": payloads[prompt_turn[incoming[rid]["hasActionResult"][0]]]["turn_index"],
            "error": message.get("error"),
            "reported_status": data.get("status") if isinstance(data, dict) else None,
            "describes_object_ids": sorted(outgoing[rid]["describesObject"]),
            "content_sha256": hashlib.sha256(
                json.dumps(content, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest(),
        }

    walkthrough = None
    if candidates:
        oid, reqs = candidates[0]
        walkthrough = {
            "process_object_id": oid,
            "business_identity": payloads[oid],
            "distinct_response_count": len(object_responses[oid]),
            "ordering_basis": "explicit transcript-alternation Turn chain, source message_index, then call_index; not inferred causality",
            "steps": [{
                "response_id": request_owner[req],
                "turn_id": response_turn[request_owner[req]],
                "prompt_id": turn_prompt[response_turn[request_owner[req]]],
                "turn_index": payloads[response_turn[request_owner[req]]]["turn_index"],
                "request_id": req,
                "message_index": payloads[req]["message_index"],
                "call_index": payloads[req]["call_index"],
                "tool_name": payloads[req]["call"]["name"],
                "arguments": payloads[req]["call"]["arguments"],
                "result_records": [result_summary(rid)
                                   for rid in incoming[req]["resultOf"]],
            } for req in reqs],
        }

    return {
        "input": {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                  "query_inputs": ["OCEL objects", "O2O", "events", "E2O"]},
        "graph_audit": {
            "passed": True, "errors": [],
            "checks": ["object/event ID uniqueness", "no dangling O2O/E2O",
                       "nine relation domain/range signatures", "no duplicate O2O",
                       "no cross-simulation O2O", "one Response per request",
                       "one request per result", "one record event per observed message",
                       "one aligned Prompt/Response pair per Turn", "ordered partial input composition",
                       "direct next-Turn chains within simulations", "result admission into immediate next Turn"],
        },
        "temporal_admission": {
            "turns": len(by_type["Turn"]), "prompts": len(by_type["Prompt"]),
            "instructions": len(by_type["Instruction"]), "simulations": len(turns_by_simulation),
            "next_turn_links": relation_counts["hasNextTurn"],
            "input_result_references": relation_counts["hasActionResult"],
            "classified_input_messages": relation_counts["hasInstruction"] + relation_counts["hasActionResult"],
            "block_kind_histogram": dict(sorted(prompt_block_kinds.items())),
            "block_size_histogram": dict(sorted(prompt_block_sizes.items())),
            "admission_basis": "transcript_alternation", "capture_completeness": "partial",
            "capture_scope": "newly_visible_input",
        },
        "cross_turn_result_admission": {
            "result_count": len(result_admissions),
            "source_turn_count": len({a["source_turn_id"] for a in result_admissions}),
            "destination_turn_count": len({a["destination_turn_id"] for a in result_admissions}),
            "direct_next_turn_count": len(result_admissions), "all_direct_next_turn": True,
            "samples": sorted(result_admissions, key=lambda a: a["result_id"])[:12],
            "interpretation": "Recorded result membership in the next partial Prompt; no claim of full input capture or causal influence",
        },
        "object_counts": {key: len(value) for key, value in sorted(by_type.items())},
        "relation_counts": dict(sorted(relation_counts.items())),
        "event_counts": dict(sorted(Counter(e["type"] for e in log["events"]).items())),
        "response_request_count_histogram": dict(sorted(response_request_histogram.items())),
        "multi_request_responses": sum(n for k, n in response_request_histogram.items() if k > 1),
        "request_result_count_histogram": dict(sorted(request_result_histogram.items())),
        "business_object_kinds": dict(sorted(Counter(
            payloads[oid]["kind"] for oid in by_type["ProcessObject"]
        ).items())),
        "business_objects_targeted_from_multiple_responses": sum(
            len(rs) > 1 for rs in object_responses.values()),
        "orders_targeted_from_multiple_responses": sum(
            len(object_responses[oid]) > 1 for oid in order_ids),
        "orders_described_from_multiple_responses": sum(
            len(described_responses[oid]) > 1 for oid in order_ids),
        "responses_targeting_multiple_business_objects": sum(
            n > 1 for n in response_object_counts),
        "orders_with_lookup_before_named_action_request": len(candidates),
        "walkthrough": walkthrough,
        "interpretation_limits": [
            "Turns and partial Prompts are admitted by a declared single-agent transcript-alternation profile; complete provider input and reused History remain unobserved.",
            "Message order is a recorded observation order, not a causal edge.",
            "Multiple calls in one Response do not prove overlapping executions.",
            "Tool labels and reported result status do not prove business-state changes.",
            "The benchmark contains simulated retail episodes, not production retail logs.",
            "Queries demonstrate graph usability; no comparison or generalization claim is made.",
        ],
    }


def render(result: dict) -> str:
    lines = [
        "# Object-centric queries on the public retail trace", "",
        "## Artifact", "",
        "OCEL-only query output for the second-stage public retail test.", "",
        "## Purpose", "",
        "Demonstrate business-object retrieval across model interactions and result admission "
        "into subsequent partial Prompts using the generated qualified graph.", "",
        "## Implements", "",
        "The object-centric analysis part of the second-stage public-trace reconstruction, "
        "using the transcript-alternation admission rule.", "",
        "## Scope", "",
        "These queries read only the generated OCEL graph. They use `hasPrompt`, `hasResponse`, "
        "`hasNextTurn`, `hasInstruction`, `hasActionResult`, `hasActionRequest`, "
        "`targetsObject`, `resultOf`, and `describesObject`; the original benchmark JSON "
        "is not an analysis input. Payload fields provide tool labels, business IDs, and "
        "captured message positions. Graph relations determine the associations.", "",
        "The single-agent linear transcript profile admits one Turn and partial Prompt for "
        "each provider-backed Response. The Prompt records only newly visible input messages. "
        "This temporal membership rule does not recover complete provider inputs, reused "
        "History, or Execution attempts.", "",
        "## Counts", "",
        "| Query | Count |", "|---|---:|",
        f"| Response occurrences with multiple ActionRequests | {result['multi_request_responses']:,} |",
        f"| Requests with exactly one corresponding result | {result['request_result_count_histogram'].get(1, 0):,} |",
        f"| Business objects targeted from multiple Responses | {result['business_objects_targeted_from_multiple_responses']:,} |",
        f"| Orders targeted from multiple Responses | {result['orders_targeted_from_multiple_responses']:,} |",
        f"| Orders described in results belonging to multiple Responses | {result['orders_described_from_multiple_responses']:,} |",
        f"| Responses targeting multiple business objects | {result['responses_targeting_multiple_business_objects']:,} |",
        f"| Orders with an earlier get_order_details request and a later named order-action request | {result['orders_with_lookup_before_named_action_request']:,} |", "",
        "The last query groups explicit `targetsObject` links to the same simulation-scoped "
        "Order. It searches captured message order for `get_order_details` followed by one "
        "of the listed modification, cancellation, return, or exchange tool names. "
        "It does not classify observed calls as successful state changes.", "",
        "## Transcript alternation and cross-Turn result admission", "",
        "| Query | Count |", "|---|---:|",
        f"| Turns with one partial Prompt and one Response | {result['temporal_admission']['turns']:,} |",
        f"| Direct hasNextTurn links | {result['temporal_admission']['next_turn_links']:,} |",
        f"| User-message Instructions admitted to Prompts | {result['temporal_admission']['instructions']:,} |",
        f"| Existing ActionResults reused in subsequent Prompts | {result['cross_turn_result_admission']['result_count']:,} |",
        f"| Distinct subsequent Prompts receiving tool results | {result['cross_turn_result_admission']['destination_turn_count']:,} |", "",
        "For each result the query traverses the source Turn's Response to its ActionRequest, "
        "finds the ActionResult through `resultOf`, and finds the next Prompt through "
        "`hasActionResult`. It verifies that the source and destination Turns have an explicit "
        "`hasNextTurn` link. This is input membership under the declared source profile, "
        "not a measured causal effect of the result on the later Response.", "",
        "## One order across several Turns", "",
    ]
    example = result["walkthrough"]
    if example:
        identity = example["business_identity"]
        lines.extend([
            f"Simulation: `{identity['simulation_id']}`. Order: `{identity['business_id']}`. "
            f"The same Order object is targeted from {example['distinct_response_count']} "
            "distinct Responses and their associated Turns.", "",
            "| Turn ordinal | Source message index | Request tool | Result message index | Admitted into Turn | Reported result status |",
            "|---:|---:|---|---:|---:|---|",
        ])
        for step in example["steps"]:
            records = step["result_records"]
            indexes = ", ".join(str(r["message_index"]) for r in records) or "none"
            statuses = ", ".join(str(r["reported_status"]) if r["reported_status"] is not None
                                 else "not present" for r in records) or "none"
            destinations = ", ".join(str(r["admitted_turn_index"]) for r in records) or "none"
            lines.append(f"| {step['turn_index']} | {step['message_index']} | `{step['tool_name']}` | {indexes} | {destinations} | {statuses} |")
        lines.extend([
            "", "Each row is recovered by traversing "
            "`Turn → hasResponse → Response → hasActionRequest → ActionRequest → targetsObject → Order`, "
            "then locating the ActionResult whose `resultOf` points back to that request. "
            "The Order joins the rows across Turns. The result's next-Prompt membership "
            "is explicit in `hasActionResult`. This is a graph traversal, not an inferred causal chain.", "",
            "A returned status is a statement in the observed result payload. There is no "
            "independent database snapshot or execution-boundary evidence in this capture, "
            "so the table does not establish that any particular request changed the Order.", "",
        ])
    lines.extend([
        "## Validation and limitations", "",
        "The query code audits O2O domain/range signatures, request and result ownership, "
        "cross-simulation separation, dangling edges, duplicate identities, record-event "
        "correspondence, Turn ownership, ordered partial input composition, and direct "
        "next-Turn result membership before running the queries. Ordering uses source message positions; "
        "simultaneous execution and causal effects remain unmeasured.", "",
        "The public traces are externally generated benchmark simulations. This result "
        "demonstrates object-centric retrieval from the evidenced fragment of LoopOCEL. "
        "It does not establish a complete nine-class reconstruction, comparative advantage, "
        "or causal validity.", "",
        "## Usage", "",
        "Machine-readable counts, graph IDs, arguments, and result-content hashes are in "
        "`results/tau-retail-round2/analysis.json`. Reproduce with:", "", "```sh",
        "python src/loopocel/tau_retail_round2/analyze.py results/tau-retail-round2/loopocel.json",
        "```", "",
        "## Provenance", "",
        "Generated from the pinned source's rebuilt OCEL artifact. The exact OCEL "
        "SHA-256 is recorded in analysis.json. No provider calls or source-data queries "
        "are performed by this analysis.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocel", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path("results/tau-retail-round2/analysis.json"))
    parser.add_argument("--document", type=Path,
                        default=Path("results/tau-retail-round2/object-walkthrough.md"))
    args = parser.parse_args()
    result = query(args.ocel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.document.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    args.document.write_text(render(result))
    print(json.dumps({k: v for k, v in result.items() if k not in {"walkthrough", "input"}}, indent=2))


if __name__ == "__main__":
    main()
