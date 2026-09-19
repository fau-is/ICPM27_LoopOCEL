"""Independent, OCEL-derived descriptive analysis of the freight factorial run.

Object counts, decisions, event incidences, and history provenance are read from
the OCEL graph. Experiment metadata identifies cells and predeclared decision
landmarks; it never substitutes a decision not present in the graph. A failed or
unreached landmark remains an explicit outcome in the trajectory denominator.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random


OBJECT_TYPES = (
    "Turn", "ProcessObject", "Prompt", "Response", "Instruction", "History",
    "ActionRequest", "Execution", "ActionResult",
)
RELATIONS = {
    "hasPrompt": ("Turn", "Prompt"), "hasResponse": ("Turn", "Response"),
    "hasNextTurn": ("Turn", "Turn"), "hasInstruction": ("Prompt", "Instruction"),
    "hasHistory": ("Prompt", "History"), "hasActionResult": ("Prompt", "ActionResult"),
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def distribution(values):
    counts = Counter(values)
    n = sum(counts.values())
    return {"n": n, "counts": dict(sorted(counts.items())),
            "probabilities": {k: v / n for k, v in sorted(counts.items())} if n else {}}


def total_variation(left, right):
    """Distance between empirical categorical distributions, in [0, 1]."""
    require(left and right, "TV requires two nonempty samples")
    a, b = Counter(left), Counter(right)
    return sum(abs(a[k] / len(left) - b[k] / len(right)) for k in a.keys() | b.keys()) / 2


def paired_contrast(left, right, *, iterations=2000, seed=190918):
    """Resample paired scenarios, retaining the same pair in both conditions.

    The percentile interval describes variation across this scenario set. One
    trajectory per cell/scenario does not identify within-prompt model variance.
    """
    require(len(left) == len(right) and left, "Paired contrast requires equal nonempty samples")
    require(iterations > 0, "Bootstrap iterations must be positive")
    rng, n = random.Random(seed), len(left)
    estimates = []
    for _ in range(iterations):
        indices = [rng.randrange(n) for _ in range(n)]
        estimates.append(total_variation([left[i] for i in indices], [right[i] for i in indices]))
    estimates.sort()
    return {"n_pairs": n, "tv": total_variation(left, right),
            "paired_disagreement": sum(a != b for a, b in zip(left, right)) / n,
            "tv_bootstrap_percentile_95": [estimates[int(.025 * (iterations - 1))],
                                            estimates[int(.975 * (iterations - 1))]],
            "bootstrap_iterations": iterations, "bootstrap_seed": seed,
            "transitions": dict(sorted(Counter(canonical([a, b]) for a, b in zip(left, right)).items())),
            "left": distribution(left), "right": distribution(right)}


def graph_view(log):
    """Decode identity and explicit relations without importing the generator."""
    objects = {obj["id"]: obj for obj in log["objects"]}
    require(len(objects) == len(log["objects"]), "Duplicate OCEL object ID")
    payloads, incoming, outgoing = {}, defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for oid, obj in objects.items():
        require(obj["type"] in OBJECT_TYPES, f"Unknown OCEL class: {obj['type']}")
        attrs = [a for a in obj.get("attributes", []) if a["name"] == "payload"]
        require(bool(attrs), f"Missing object payload: {oid}")
        payloads[oid] = json.loads(attrs[0]["value"])
        seen = set()
        for rel in obj.get("relationships", []):
            target, qualifier = rel["objectId"], rel["qualifier"]
            require(target in objects, f"Dangling O2O target: {target}")
            require((qualifier, target) not in seen, f"Duplicate O2O edge: {oid} {qualifier} {target}")
            seen.add((qualifier, target))
            require(qualifier in RELATIONS, f"Unexpected O2O qualifier: {qualifier}")
            require((obj["type"], objects[target]["type"]) == RELATIONS[qualifier],
                    f"O2O domain/range mismatch: {oid} {qualifier} {target}")
            outgoing[oid][qualifier].append(target)
            incoming[target][qualifier].append(oid)
    decisions = {}
    for oid, obj in objects.items():
        if obj["type"] == "Turn":
            require(len(outgoing[oid]["hasPrompt"]) == 1, f"Turn needs one complete Prompt: {oid}")
            require(len(outgoing[oid]["hasResponse"]) <= 1, f"Turn has multiple Responses: {oid}")
        if obj["type"] == "Response":
            require(len(incoming[oid]["hasResponse"]) == 1, f"Response needs one owning Turn: {oid}")
        if obj["type"] != "ActionRequest":
            continue
        owners = incoming[oid]["hasActionRequest"]
        require(len(owners) == 1, f"Request needs one owning Response: {oid}")
        turn = incoming[owners[0]]["hasResponse"]
        require(len(turn) == 1, f"Request owner lacks a unique Turn: {oid}")
        payload = payloads[oid]
        require(isinstance(payload.get("name"), str) and isinstance(payload.get("arguments"), dict),
                f"Malformed request payload: {oid}")
        decisions[oid] = {"request_id": oid, "response_id": owners[0], "turn_id": turn[0],
                          "name": payload["name"], "arguments": payload["arguments"]}
    event_ids, incidence, e2o_count = set(), defaultdict(Counter), 0
    for event in log["events"]:
        require(event["id"] not in event_ids, f"Duplicate OCEL event: {event['id']}")
        event_ids.add(event["id"])
        targets = set()
        for rel in event.get("relationships", []):
            require(rel["objectId"] in objects, f"Dangling event-object target: {rel['objectId']}")
            targets.add(rel["objectId"])
            e2o_count += 1
        # An event can mention one object in multiple roles. Count it once for
        # event-type incidence; raw E2O edge totals are reported separately.
        for oid in targets:
            incidence[oid][event["type"]] += 1
    counts = Counter(obj["type"] for obj in objects.values())
    process_kinds = Counter()
    object_rows = []
    for oid, obj in objects.items():
        kind = ""
        if obj["type"] == "ProcessObject":
            kind = payloads[oid].get("kind", "Unknown")
            require(isinstance(kind, str) and bool(kind), f"Invalid ProcessObject kind: {oid}")
            for attr in obj.get("attributes", []):
                if attr["name"] == "state":
                    state_kind = json.loads(attr["value"]).get("kind", kind)
                    require(state_kind == kind, f"ProcessObject changes business kind: {oid}")
            process_kinds[kind] += 1
        object_rows.append({"object_id": oid, "object_type": obj["type"], "business_kind": kind,
                            "event_count": sum(incidence[oid].values()),
                            "event_types": dict(sorted(incidence[oid].items())),
                            "outgoing_o2o": sum(len(ids) for ids in outgoing[oid].values()),
                            "incoming_o2o": sum(len(ids) for ids in incoming[oid].values())})
    require(sum(counts.values()) == len(objects), "Class count sum mismatch")
    require(sum(process_kinds.values()) == counts["ProcessObject"], "Business-kind count sum mismatch")
    return {"objects": objects, "payloads": payloads, "incoming": incoming, "outgoing": outgoing,
            "decisions": decisions, "object_rows": object_rows,
            "counts": {typ: counts[typ] for typ in OBJECT_TYPES},
            "business_kinds": dict(sorted(process_kinds.items())),
            "events": len(event_ids), "e2o_edges": e2o_count,
            "o2o_edges": sum(len(obj.get("relationships", [])) for obj in objects.values())}


LANDMARKS = ("after_first_listing", "after_first_inspection", "first_booking")
METRICS = ("first_turn", *LANDMARKS)


def semantic_label(action, role_by_object):
    name, args = action["name"], action["arguments"]
    if name not in {"book_shipment", "inspect_sailing"}:
        return name
    vessel = args.get("vessel_id")
    role = role_by_object.get(vessel, "unmapped_vessel")
    require(isinstance(role, str), "Vessel semantic role must be a string")
    return name + ":" + role


def turn_decision(view, turn_id, status, roles):
    """Read a landmark's output from the OCEL, including final/non-decisions."""
    if turn_id is None:
        return {"tool": "not_reached", "semantic": "not_reached", "turn_id": None}
    require(turn_id in view["objects"] and view["objects"][turn_id]["type"] == "Turn",
            f"Landmark names a missing/non-Turn object: {turn_id}")
    responses = view["outgoing"][turn_id]["hasResponse"]
    if not responses:
        category = "no_response:" + status
        return {"tool": category, "semantic": category, "turn_id": turn_id}
    response = responses[0]
    requests = view["outgoing"][response]["hasActionRequest"]
    require(len(requests) <= 1, "Round-three profile expects one request per response")
    if requests:
        action = view["decisions"][requests[0]]
        return {"tool": action["name"], "semantic": semantic_label(action, roles),
                "turn_id": turn_id, "request_id": requests[0]}
    message = view["payloads"][response].get("message", {})
    try:
        action = json.loads(message.get("content", ""))
    except (ValueError, TypeError):
        action = None
    if isinstance(action, dict) and action.get("name") == "final":
        return {"tool": "final", "semantic": "final", "turn_id": turn_id}
    return {"tool": "unadmitted_response", "semantic": "unadmitted_response", "turn_id": turn_id}


def final_process_states(view):
    states = {}
    for oid, obj in view["objects"].items():
        if obj["type"] != "ProcessObject":
            continue
        attrs = [a for a in obj.get("attributes", []) if a["name"] == "state"]
        # ISO timestamps in this controlled-harness profile are all explicit UTC.
        # State ordering is an attribute-history operation, never a causal edge.
        states[oid] = json.loads(max(attrs, key=lambda a: a["time"])["value"]) if attrs else view["payloads"][oid]
    return states


def graph_landmarks(view):
    """Recompute declared landmarks through explicit continuation/result edges."""
    turns = {oid for oid, obj in view["objects"].items() if obj["type"] == "Turn"}
    if not turns:
        return {key: None for key in METRICS}
    roots = [oid for oid in turns if not view["incoming"][oid]["hasNextTurn"]]
    require(len(roots) == 1, "Linear trajectory needs exactly one initial Turn")
    ordered, current = [], roots[0]
    while current is not None:
        require(current not in ordered, "Cycle in hasNextTurn")
        ordered.append(current)
        successors = view["outgoing"][current]["hasNextTurn"]
        require(len(successors) <= 1, "Round-three trajectory must be linear")
        current = successors[0] if successors else None
    require(set(ordered) == turns, "Disconnected Turn graph")
    result = {key: None for key in METRICS}
    result["first_turn"] = ordered[0]
    seen = set()
    for turn in ordered:
        for response in view["outgoing"][turn]["hasResponse"]:
            for request in view["outgoing"][response]["hasActionRequest"]:
                name = view["decisions"][request]["name"]
                if name == "book_shipment" and "first_booking" not in seen:
                    result["first_booking"] = turn
                    seen.add("first_booking")
                key = {"list_sailings": "after_first_listing", "inspect_sailing": "after_first_inspection"}.get(name)
                finished = any(view["outgoing"][execution]["producesResult"]
                               for execution in view["outgoing"][request]["hasExecution"])
                if key and key not in seen and finished:
                    following = view["outgoing"][turn]["hasNextTurn"]
                    result[key] = following[0] if following else None
                    seen.add(key)
    return result


def _metadata(protocol):
    condition = protocol["condition"]
    require(condition["disclosure"] in {"broad", "narrow"}, "Unexpected disclosure condition")
    require(condition["history"] in {"full", "headless"}, "Unexpected history condition")
    return {"provider": protocol["provider"], "model": protocol.get("model", "unknown"),
            "case_id": str(protocol["case_id"]), "disclosure": condition["disclosure"],
            "history": condition["history"],
            "archetype": protocol.get("scenario", {}).get("archetype", "unspecified")}


def case_role_maps(root):
    """Read semantic role maps only from hash-verified frozen case definitions.

    Per-trajectory protocol.json files carry no hash of their own, so they must
    not decide the semantic decision labels this analysis publishes.
    """
    root = Path(root)
    schedule_path = root / "study-protocol.json"
    require(schedule_path.is_file(), f"Frozen study protocol required for case definitions: {root}")
    hashes = read_json(schedule_path).get("case_hashes")
    require(isinstance(hashes, dict) and bool(hashes), f"Study protocol declares no frozen case hashes: {root}")
    roles = {}
    for case_id, expected in sorted(hashes.items()):
        path = root / "cases" / f"{case_id}.json"
        require(path.is_file(), f"Missing frozen case definition: {path}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                f"Frozen case definition changed: {case_id}")
        mapping = read_json(path).get("role_by_object", {})
        require(isinstance(mapping, dict), f"Invalid role map in frozen case definition: {case_id}")
        roles[str(case_id)] = mapping
    return roles


def read_trajectory(directory, root, planned=None, *, case_roles):
    directory, root = Path(directory), Path(root)
    protocol_path = directory / "protocol.json"
    require(protocol_path.exists() or planned is not None, f"Missing protocol: {directory}")
    protocol = read_json(protocol_path) if protocol_path.exists() else planned
    require(protocol.get("cohort", "formal") == "formal", "Pilot trajectory passed to formal analysis")
    row = _metadata(protocol)
    if planned is not None:
        expected = _metadata(planned)
        for key in ("provider", "model", "case_id", "disclosure", "history"):
            require(row[key] == expected[key], f"Protocol/schedule mismatch: {directory} {key}")
    row["directory"] = str(directory.relative_to(root))
    result_path, log_path = directory / "run-result.json", directory / "loopocel.json"
    result = read_json(result_path) if result_path.exists() else {"status": "missing_result"}
    row["status"] = result.get("status", "unknown_status")
    if not result_path.exists() and not protocol_path.exists():
        row["status"] = "not_started"
    row["business_success"] = result.get("business_success")
    row["base_messages_sha256"] = (hashlib.sha256(canonical(protocol["base_messages"]).encode()).hexdigest()
                                        if "base_messages" in protocol else None)
    row["ocel_present"] = log_path.exists()
    row["sources"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                      for name in ("protocol.json", "run-result.json", "decision-index.json", "loopocel.json")
                      if (directory / name).exists()}
    row["object_rows"], row["all_turn_decisions"] = [], []
    if not log_path.exists():
        outcome = "missing_ocel:" + row["status"]
        row.update(counts=None, business_kinds={}, total_objects=None, events=None, o2o_edges=None, e2o_edges=None,
                   landmarks={key: {"tool": outcome, "semantic": outcome, "turn_id": None} for key in METRICS},
                   terminal_booking_role="unknown_missing_ocel", terminal_booking_role_oracle=result.get("booking_role"),
                   final_process_states={})
        return row
    view = graph_view(read_json(log_path))
    index_path = directory / "decision-index.json"
    require(index_path.exists(), f"OCEL exists without landmark index: {directory}")
    index = read_json(index_path)
    require(set(index["landmarks"]) == set(LANDMARKS), "Unexpected landmark index keys")
    derived = graph_landmarks(view)
    require({key: derived[key] for key in LANDMARKS} == index["landmarks"],
            f"Declared landmark index differs from OCEL graph: {directory}")
    declared = protocol.get("scenario", {}).get("role_by_object", {})
    require(isinstance(declared, dict), "Missing/invalid scenario role map")
    require(row["case_id"] in case_roles, f"No frozen case definition for this trajectory: {directory}")
    roles = case_roles[row["case_id"]]
    require(declared == roles, f"Trajectory role map differs from the frozen case definition: {directory}")
    row["landmarks"] = {key: turn_decision(view, derived[key], row["status"], roles) for key in METRICS}
    row.update({key: view[key] for key in ("counts", "business_kinds", "events", "o2o_edges", "e2o_edges", "object_rows")})
    row["total_objects"] = sum(row["counts"].values())
    row["all_turn_decisions"] = [turn_decision(view, oid, row["status"], roles)
                                 for oid, obj in view["objects"].items() if obj["type"] == "Turn"]
    if row["history"] == "headless":
        require(row["counts"]["History"] == 0, f"Headless trajectory contains History: {directory}")
    states = final_process_states(view)
    bookings = [state.get("vessel_id") for state in states.values()
                if state.get("kind") == "Shipment" and state.get("vessel_id")]
    row["terminal_booking_role"] = roles.get(bookings[0], "unmapped_vessel") if len(bookings) == 1 else (
        "unbooked" if not bookings else "multiple_bookings")
    booked_oracle = result.get("booked_vessel_id")
    row["terminal_booking_role_oracle"] = roles.get(booked_oracle, "unmapped_vessel") if booked_oracle else "unbooked"
    if "booked_vessel_id" in result:
        require((bookings[0] if len(bookings) == 1 else None) == booked_oracle,
                f"OCEL booking state differs from business oracle: {directory}")
    scenario = protocol.get("scenario", {})
    if "shipment_id" in scenario and "customer_id" in scenario:
        reconstructed_success = bool(states.get(scenario["shipment_id"]) and
                                     states.get(scenario["customer_id"], {}).get("last_update"))
        row["business_success_from_ocel"] = reconstructed_success
        if isinstance(row["business_success"], bool):
            require(reconstructed_success == row["business_success"],
                    f"OCEL completion state differs from business oracle: {directory}")
    row["final_process_states"] = states
    return row


def collect(root):
    root = Path(root).resolve()
    schedule_path = root / "study-protocol.json"
    case_roles = case_role_maps(root)
    if schedule_path.exists() and "trajectories" in read_json(schedule_path):
        schedule = read_json(schedule_path)
        rows = []
        for entry in schedule["trajectories"]:
            if entry.get("cohort", "formal") != "formal":
                continue
            directory = (root / entry["directory"]).resolve()
            require(directory.is_relative_to(root), "Scheduled directory escapes study root")
            rows.append(read_trajectory(directory, root, entry, case_roles=case_roles))
        coverage_basis = "frozen explicit trajectory schedule; missing attempts retained"
    else:
        rows = [read_trajectory(p.parent, root, case_roles=case_roles)
                for p in sorted((root / "trajectories").rglob("protocol.json"))]
        coverage_basis = "registered formal protocols; never-started slots require a frozen explicit schedule"
    require(bool(rows), "No formal trajectories found")
    identities = [(r["provider"], r["disclosure"], r["history"], r["case_id"]) for r in rows]
    require(len(set(identities)) == len(identities), "Duplicate provider/condition/case cell")
    instruction_hashes = defaultdict(set)
    for row in rows:
        if row["base_messages_sha256"]:
            instruction_hashes[(row["provider"], row["case_id"])].add(row["base_messages_sha256"])
    require(all(len(hashes) == 1 for hashes in instruction_hashes.values()),
            "Base instructions/task differ across ablation cells")
    return rows, coverage_basis


def summarize(rows, *, iterations=2000):
    cells = defaultdict(list)
    for row in rows:
        cells[(row["provider"], row["disclosure"], row["history"])].append(row)
    cell_results, contrasts = [], []
    for (provider, disclosure, history), items in sorted(cells.items()):
        cell_results.append({"provider": provider, "disclosure": disclosure, "history": history,
            "n": len(items), "ocel_logs": sum(item["ocel_present"] for item in items),
            "statuses": distribution([item["status"] for item in items]),
            "business_success": distribution([str(item["business_success"]).lower() for item in items]),
            "terminal_booking_role": distribution([item["terminal_booking_role"] for item in items]),
            "landmarks": {key: {dimension: distribution([item["landmarks"][key][dimension] for item in items])
                                  for dimension in ("tool", "semantic")} for key in METRICS},
            "all_turn_descriptive": {dimension: distribution([decision[dimension] for item in items
                                                                for decision in item["all_turn_decisions"]])
                                     for dimension in ("tool", "semantic")},
            "by_archetype": [{"archetype": archetype, "n": sum(r["archetype"] == archetype for r in items),
                              "landmarks": {key: distribution([r["landmarks"][key]["semantic"] for r in items
                                                               if r["archetype"] == archetype]) for key in METRICS},
                              "terminal_booking_role": distribution([r["terminal_booking_role"] for r in items
                                                                       if r["archetype"] == archetype])}
                             for archetype in sorted({r["archetype"] for r in items})]})
    providers = sorted({key[0] for key in cells})
    comparisons = [("disclosure", ("broad", history), ("narrow", history)) for history in ("full", "headless")]
    comparisons += [("history", (disclosure, "full"), (disclosure, "headless")) for disclosure in ("broad", "narrow")]
    for provider in providers:
        for factor, left_cell, right_cell in comparisons:
            left_rows, right_rows = cells[(provider, *left_cell)], cells[(provider, *right_cell)]
            if not left_rows or not right_rows:
                continue
            left, right = ({row["case_id"]: row for row in group} for group in (left_rows, right_rows))
            require(set(left) == set(right), f"Unpaired scenario coverage: {provider} {left_cell} vs {right_cell}")
            case_ids = sorted(left)
            metrics = [(key, dimension) for key in METRICS for dimension in ("tool", "semantic")]
            metrics.append(("terminal_booking_role", "semantic"))
            for landmark, dimension in metrics:
                def label(row):
                    return row[landmark] if landmark == "terminal_booking_role" else row["landmarks"][landmark][dimension]
                a, b = [label(left[c]) for c in case_ids], [label(right[c]) for c in case_ids]
                contrast = {"provider": provider, "factor": factor,
                            "left_condition": {"disclosure": left_cell[0], "history": left_cell[1]},
                            "right_condition": {"disclosure": right_cell[0], "history": right_cell[1]},
                            "landmark": landmark, "dimension": dimension, "case_ids": case_ids,
                            **paired_contrast(a, b, iterations=iterations)}
                reached = [c for c in case_ids if landmark == "terminal_booking_role" or
                           (left[c]["landmarks"][landmark]["turn_id"] is not None and
                            right[c]["landmarks"][landmark]["turn_id"] is not None)]
                contrast["both_reached"] = len(reached)
                contrast["conditional_on_both_reached"] = paired_contrast(
                    [label(left[c]) for c in reached], [label(right[c]) for c in reached], iterations=iterations
                ) if reached else None
                contrast["interpretation"] = ("Paired scenario-level descriptive contrast. Later landmarks can follow different earlier paths; "
                                              "conditioning on reaching them is selected and not an isolated causal effect.")
                contrasts.append(contrast)
    return cell_results, contrasts


def write_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def reports(root, output, *, iterations=2000):
    root, output = Path(root).resolve(), Path(output).resolve()
    rows, coverage_basis = collect(root)
    cells, contrasts = summarize(rows, iterations=iterations)
    output.mkdir(parents=True, exist_ok=True)
    metadata = ("directory", "provider", "model", "case_id", "disclosure", "history", "ocel_present")
    class_rows, kind_rows, object_rows, event_rows, decision_rows = [], [], [], [], []
    for row in rows:
        base = {key: row[key] for key in metadata}
        for typ in OBJECT_TYPES:
            count = row["counts"][typ] if row["counts"] is not None else None
            class_rows.append({**base, "object_type": typ, "count": count, "total_objects": row["total_objects"],
                               "proportion": count / row["total_objects"] if row["total_objects"] else None})
        for kind, count in row["business_kinds"].items():
            kind_rows.append({**base, "business_kind": kind, "count": count,
                              "process_object_total": row["counts"]["ProcessObject"],
                              "proportion": count / row["counts"]["ProcessObject"]})
        for obj in row["object_rows"]:
            object_rows.append({**base, **obj, "event_types_json": canonical(obj["event_types"])})
            for event_type, count in obj["event_types"].items():
                event_rows.append({**base, "object_id": obj["object_id"], "object_type": obj["object_type"],
                                   "business_kind": obj["business_kind"], "event_type": event_type,
                                   "count": count, "total_object_event_incidence": obj["event_count"],
                                   "proportion": count / obj["event_count"]})
        for landmark, decision in row["landmarks"].items():
            decision_rows.append({**base, "landmark": landmark, **decision, "status": row["status"]})
    write_csv(output / "per-ocel-class-distribution.csv", (*metadata, "object_type", "count", "total_objects", "proportion"), class_rows)
    write_csv(output / "per-ocel-business-kind-distribution.csv", (*metadata, "business_kind", "count", "process_object_total", "proportion"), kind_rows)
    write_csv(output / "per-object-inventory.csv", (*metadata, "object_id", "object_type", "business_kind", "event_count",
                                                "outgoing_o2o", "incoming_o2o", "event_types_json"), object_rows)
    write_csv(output / "per-object-event-distribution.csv", (*metadata, "object_id", "object_type", "business_kind", "event_type",
                                                           "count", "total_object_event_incidence", "proportion"), event_rows)
    write_csv(output / "landmark-decisions.csv", (*metadata, "landmark", "turn_id", "request_id", "tool", "semantic", "status"), decision_rows)
    incomplete = [r["directory"] for r in rows if r["status"] in {"not_started", "missing_result", "running"}
                  or not r["ocel_present"]]
    summary = {"schema_version": "freight-factorial-ocel-analysis/1", "coverage_basis": coverage_basis,
               "trajectory_slots": len(rows), "ocel_logs": sum(row["ocel_present"] for row in rows),
               "incomplete_trajectories": incomplete, "formal_complete": not incomplete,
               "cell_sizes_all_20": all(cell["n"] == 20 for cell in cells), "cells": cells, "contrasts": contrasts,
               "design_2x4x20_complete": (len(rows) == 160 and len(cells) == 8 and
                                           all(cell["n"] == 20 for cell in cells) and not incomplete),
               "limitations": [
                   "Twenty paired scenarios per cell, one model trajectory each; these are empirical scenario-level decision distributions.",
                   "The percentile bootstrap resamples paired scenarios. Scenarios are designed, not an IID population sample, so intervals are descriptive.",
                   "Conditional contrasts among trajectories reaching a later landmark are selected after earlier decisions; they are not isolated causal effects.",
                   "All-turn counts weight longer trajectories more and are descriptive only. Landmark distributions retain unreached and failure outcomes.",
                   "Provider results are reported separately; exact model aliases and evidence hashes remain attached to each trajectory.",
                   "Class counts are computed from each OCEL, with explicit zeros for absent classes. A missing OCEL has unavailable counts, not invented zero objects.",
                   "An event is counted once per object for event-type incidence, even if multiple event-object roles mention that object.",
               ]}
    write_json(output / "summary.json", summary)
    write_json(output / "trajectories.json", rows)
    render_html(output / "index.html", summary, rows)
    return summary


def render_html(path, summary, rows):
    """One self-contained review page; no raw prompt or provider text embedded."""
    public_rows = [{key: value for key, value in row.items()
                    if key not in {"final_process_states", "all_turn_decisions", "sources"}} for row in rows]
    data = json.dumps({"summary": summary, "rows": public_rows, "classes": OBJECT_TYPES}, ensure_ascii=False).replace("<", "\\u003c")
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Freight multi-turn ablation · OCEL evidence</title><style>
:root{font:15px/1.55 system-ui;color:#142638;background:#eef3f5}body{max-width:1280px;margin:0 auto;padding:32px}
h1{line-height:1.1;font-size:38px;margin-bottom:10px}h2{font-size:24px;margin:30px 0 12px}.eyebrow{letter-spacing:.12em;font-size:12px;color:#57727f}
.card{background:white;border:1px solid #dce5e8;border-radius:14px;padding:22px;margin:14px 0}.muted{color:#576d7c}
select{font:inherit;max-width:100%;padding:8px;border:1px solid #b8ccd6;border-radius:6px}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{text-align:left;padding:9px 8px;border-bottom:1px solid #e4ebee;vertical-align:top}th{color:#446170;position:sticky;top:0;background:#f5f9fa}
.scroll{overflow:auto;max-height:560px}.num{font-variant-numeric:tabular-nums}.bar{height:14px;background:#247d95;border-radius:3px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.warn{color:#934616;background:#fff1db;padding:10px;border-radius:7px}code{font-size:12px}
@media(max-width:760px){body{padding:16px}.grid{grid-template-columns:1fr}h1{font-size:30px}}
</style><div class="eyebrow">LOOPOCEL · CONTROLLED FREIGHT HARNESS · ROUND THREE</div>
<h1>Decision distributions and object evidence</h1><p class="muted">Qwen and Gemma · disclosure × history · complete multi-turn trajectories</p>
<div class="card" id="coverage"></div><h2>Paired scenario contrasts</h2>
<p class="muted">TV = total variation distance between empirical decision distributions (0–1). Bootstrap intervals resample paired scenarios. All conditions and failures remain visible; later landmarks may follow different earlier paths.</p>
<div class="card"><label>Provider <select id="provider"></select></label> <label>Landmark <select id="landmark"></select></label>
<div class="scroll"><table id="contrasts"></table></div></div>
<h2>Inspect every OCEL</h2><div class="card"><label>Trajectory <select id="trajectory"></select></label><p id="trace-meta" class="muted"></p>
<div class="grid"><div><h3>Nine-class object distribution</h3><table id="classes"></table></div><div><h3>Business object kinds</h3><table id="kinds"></table><h3>Decisions at landmarks</h3><table id="decisions"></table></div></div>
<h3>Every object and its event-type distribution</h3><div class="scroll"><table id="objects"></table></div></div>
<h2>Interpretation limits</h2><div class="card"><ul id="limits"></ul></div>
<p class="muted">CSV exports: per-ocel-class-distribution.csv · per-ocel-business-kind-distribution.csv · per-object-inventory.csv · per-object-event-distribution.csv · landmark-decisions.csv. Full machine-readable results: summary.json and trajectories.json.</p>
<script type="application/json" id="data">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
const esc=v=>String(v??'unavailable').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pc=v=>v==null?'unavailable':(100*v).toFixed(1)+'%';
const table=(id,headers,rows)=>$(id).innerHTML='<thead><tr>'+headers.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody>';
const option=(v,label=v)=>'<option value="'+esc(v)+'">'+esc(label)+'</option>';
$('coverage').innerHTML='<b>'+D.summary.ocel_logs+' OCEL logs / '+D.summary.trajectory_slots+' planned trajectories</b><p>'+esc(D.summary.coverage_basis)+'</p>'+(D.summary.formal_complete?'':'<div class="warn">Interim results: '+D.summary.incomplete_trajectories.length+' trajectories are incomplete.</div>');
$('provider').innerHTML=[...new Set(D.summary.contrasts.map(c=>c.provider))].map(v=>option(v)).join('');
$('landmark').innerHTML=['first_turn','after_first_listing','after_first_inspection','first_booking','terminal_booking_role'].map(v=>option(v)).join('');
function contrasts(){const rows=D.summary.contrasts.filter(c=>c.provider===$('provider').value&&c.landmark===$('landmark').value&&c.dimension==='semantic');table('contrasts',['Factor','Conditions','N pairs','TV [95% descriptive interval]','Paired disagreement','Both reached'],rows.map(c=>[esc(c.factor),esc(c.left_condition.disclosure+'/'+c.left_condition.history+' → '+c.right_condition.disclosure+'/'+c.right_condition.history),c.n_pairs,c.tv.toFixed(3)+' ['+c.tv_bootstrap_percentile_95.map(v=>v.toFixed(3)).join(', ')+']',pc(c.paired_disagreement),c.both_reached]));}
$('provider').onchange=contrasts;$('landmark').onchange=contrasts;contrasts();
$('trajectory').innerHTML=D.rows.map((r,i)=>option(i,r.provider+' · '+r.disclosure+'/'+r.history+' · '+r.case_id+' · '+r.status)).join('');
function trace(){let r=D.rows[Number($('trajectory').value)];$('trace-meta').textContent=r.directory+' | '+r.model+' | '+(r.total_objects??'unavailable')+' objects | '+(r.events??'unavailable')+' events';table('classes',['Class','Count','Share'],D.classes.map(t=>[esc(t),r.counts?r.counts[t]:'unavailable',r.counts?pc(r.counts[t]/r.total_objects):'unavailable']));table('kinds',['Business kind','Count','Share of ProcessObject'],Object.entries(r.business_kinds).map(([k,v])=>[esc(k),v,pc(v/r.counts.ProcessObject)]));table('decisions',['Landmark','Semantic decision'],Object.entries(r.landmarks).map(([k,v])=>[esc(k),esc(v.semantic)]));table('objects',['Object ID','Class / kind','Events','Event-type distribution','O2O in / out'],r.object_rows.map(o=>['<code>'+esc(o.object_id)+'</code>',esc(o.object_type+(o.business_kind?' / '+o.business_kind:'')),o.event_count,Object.entries(o.event_types).map(([k,v])=>esc(k)+': '+v+' ('+pc(v/o.event_count)+')').join('<br>')||'No incident event',o.incoming_o2o+' / '+o.outgoing_o2o]));}
$('trajectory').onchange=trace;trace();$('limits').innerHTML=D.summary.limitations.map(s=>'<li>'+esc(s)+'</li>').join('');
</script></html>"""
    Path(path).write_text(page.replace("__DATA__", data), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Frozen study root containing formal trajectories")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    result = reports(args.root, args.output or args.root / "analysis", iterations=args.bootstrap)
    print(json.dumps({key: result[key] for key in ("trajectory_slots", "ocel_logs", "formal_complete", "cell_sizes_all_20")}, indent=2))


if __name__ == "__main__":
    main()
