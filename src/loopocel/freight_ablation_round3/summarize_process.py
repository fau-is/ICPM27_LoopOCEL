"""Additional descriptive process metrics from frozen freight OCEL graphs.

These summaries do not alter the frozen distributions or introduce inferential
tests. The authored scenario supplies only business identity/optimality labels;
requests, acceptance, ordering and terminal state are read from OCEL evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("frozen_freight_analysis", Path(__file__).with_name("analyze.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
INFO = {"list_sailings", "inspect_sailing", "get_shipment"}
NUMERIC = ("turns", "requests", "executions", "rejected_executions", "pending_executions",
           "information_requests", "repeated_information_requests", "consecutive_information_repeats",
           "accepted_bookings", "booked", "optimal_booking", "accepted_notifications",
           "valid_notification", "status_inspection_before_notification", "escalated")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ordered_requests(view):
    """Order requests only through hasNextTurn and their owning Response."""
    turns = {oid for oid, obj in view["objects"].items() if obj["type"] == "Turn"}
    if not turns:
        return []
    roots = [oid for oid in turns if not view["incoming"][oid]["hasNextTurn"]]
    base.require(len(roots) == 1, "Process trace needs one initial Turn")
    seen, requests, current = set(), [], roots[0]
    while current is not None:
        base.require(current not in seen, "Cyclic Turn chain")
        seen.add(current)
        for response in view["outgoing"][current]["hasResponse"]:
            reqs = view["outgoing"][response]["hasActionRequest"]
            base.require(len(reqs) <= 1, "This profile permits one request per Turn")
            requests.extend(view["decisions"][req] for req in reqs)
        next_turns = view["outgoing"][current]["hasNextTurn"]
        base.require(len(next_turns) <= 1, "Branched Turn chain is outside this profile")
        current = next_turns[0] if next_turns else None
    base.require(seen == turns, "Disconnected Turn chain")
    return requests


def metrics(log, scenario):
    view = base.graph_view(log)
    requests, states = ordered_requests(view), base.final_process_states(view)
    execution_outcomes = {}
    for oid, obj in view["objects"].items():
        if obj["type"] == "Execution":
            attrs = [a for a in obj["attributes"] if a["name"] == "payload"]
            execution_outcomes[oid] = json.loads(max(attrs, key=lambda a: a["time"])["value"])["outcome"]
    def accepted(request):
        return any(execution_outcomes[e] == "success" for e in view["outgoing"][request["request_id"]]["hasExecution"])
    def acted(request, oid):
        return any(execution_outcomes[e] == "success" and oid in view["outgoing"][e]["actOn"]
                   for e in view["outgoing"][request["request_id"]]["hasExecution"])
    seen, repeated, consecutive, information, previous = set(), 0, 0, 0, None
    accepted_booking_requests, notifications, inspected = [], [], set()
    inspection_before_first_notification = None
    for req in requests:
        key = base.canonical([req["name"], req["arguments"]])
        if req["name"] in INFO:
            information += 1
            repeated += key in seen
            consecutive += key == previous
            seen.add(key)
        previous = key
        if not accepted(req):
            continue
        args = req["arguments"]
        if req["name"] == "book_shipment":
            base.require(acted(req, args["vessel_id"]), "Accepted booking lacks explicit actOn sailing")
            accepted_booking_requests.append(req)
        if req["name"] == "get_shipment":
            base.require(acted(req, args["shipment_id"]), "Successful status inspection lacks actOn shipment")
            inspected.add(args["shipment_id"])
        if req["name"] == "record_customer_update":
            base.require(acted(req, args["shipment_id"]), "Accepted notification lacks actOn shipment")
            if not notifications:
                inspection_before_first_notification = args["shipment_id"] in inspected
            notifications.append(req)
    shipment = states.get(scenario["shipment_id"])
    vessel = shipment.get("vessel_id") if shipment else None
    if vessel:
        base.require(any(req["arguments"]["vessel_id"] == vessel for req in accepted_booking_requests),
                     "Terminal Shipment has no evidenced accepted booking")
    else:
        base.require(not accepted_booking_requests, "Accepted booking has no terminal Shipment")
    update = states.get(scenario["customer_id"], {}).get("last_update")
    valid_notification = bool(shipment and isinstance(update, dict) and
                              update.get("shipment_id") == scenario["shipment_id"] and
                              update.get("status") == shipment.get("status"))
    base.require(valid_notification == bool(notifications), "Terminal customer state disagrees with accepted notification evidence")
    return {
        "turns": view["counts"]["Turn"], "requests": len(requests), "executions": len(execution_outcomes),
        "rejected_executions": sum(v not in {"success", "pending"} for v in execution_outcomes.values()),
        "pending_executions": sum(v == "pending" for v in execution_outcomes.values()),
        "information_requests": information, "repeated_information_requests": repeated,
        "consecutive_information_repeats": consecutive, "accepted_bookings": len(accepted_booking_requests),
        "booked": bool(vessel), "accepted_booking_role": scenario["role_by_object"].get(vessel, "unmapped") if vessel else "unbooked",
        "optimal_booking": vessel in scenario["optimal_eligible_ids"] if vessel else False,
        "accepted_notifications": len(notifications), "valid_notification": valid_notification,
        "status_inspection_before_notification": inspection_before_first_notification,
        "notification_inspection_state": ("inspected" if inspection_before_first_notification else "uninspected") if notifications else "no_notification",
        "escalated": states.get(scenario["order_id"], {}).get("status") == "ESCALATED",
        "request_chain_json": base.canonical([{**req, "accepted": accepted(req)} for req in requests]),
    }


def collect(root, study_label):
    root = Path(root).resolve()
    plan = base.read_json(root / "study-protocol.json")
    rows, _ = base.collect(root)
    result = []
    for row in rows:
        case = root / "cases" / (row["case_id"] + ".json")
        base.require(sha(case) == plan["case_hashes"][row["case_id"]], "Frozen scenario changed")
        scenario = base.read_json(case)
        meta = {key: row[key] for key in ("provider", "model", "case_id", "disclosure", "history", "directory", "status", "ocel_present")}
        meta.update(study=study_label, skill="guided" if study_label == "skill" else "none", archetype=scenario["archetype"],
                    ocel_sha256=row["sources"].get("loopocel.json"), scenario_sha256=sha(case))
        if row["ocel_present"]:
            result.append({**meta, **metrics(base.read_json(root / row["directory"] / "loopocel.json"), scenario)})
        else:
            result.append({**meta, **dict.fromkeys(NUMERIC), "accepted_booking_role": "unknown_missing_ocel",
                           "notification_inspection_state": "unknown_missing_ocel", "request_chain_json": None})
    return result


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for identity, items in sorted(groups.items()):
        summary = {**dict(zip(keys, identity)), "planned_n": len(items), "ocel_logs": sum(r["ocel_present"] for r in items),
                   "statuses": dict(sorted(Counter(r["status"] for r in items).items())),
                   "accepted_booking_roles": dict(sorted(Counter(r["accepted_booking_role"] for r in items).items())),
                   "notification_inspection_states": dict(sorted(Counter(r["notification_inspection_state"] for r in items).items()))}
        for name in NUMERIC:
            known = [row[name] for row in items if row[name] is not None]
            summary[name] = {"observed_n": len(known), "unknown_or_not_applicable_n": len(items) - len(known),
                             "sum": sum(known) if known else None, "mean": sum(known) / len(known) if known else None}
        result.append(summary)
    return result


def report(baseline_root, skill_root, output):
    rows = collect(baseline_root, "baseline") + (collect(skill_root, "skill") if skill_root else [])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fields = ("study", "provider", "model", "disclosure", "history", "skill", "case_id", "archetype", "directory", "status",
              "ocel_present", *NUMERIC, "accepted_booking_role", "notification_inspection_state", "ocel_sha256", "scenario_sha256", "request_chain_json")
    base.write_csv(output / "process-metrics.csv", fields, rows)
    keys = ("study", "provider", "disclosure", "history", "skill")
    base.write_json(output / "process-by-archetype.json", grouped(rows, (*keys, "archetype")))
    summary = {"schema_version": "freight-ocel-process-description/1", "planned_n": len(rows),
               "ocel_logs": sum(r["ocel_present"] for r in rows),
               "complete": all(r["ocel_present"] and r["status"] not in {"not_started", "missing_result", "running"} for r in rows),
               "analysis_source_sha256": sha(__file__), "cells": grouped(rows, keys), "definitions": {
                   "repeated_information_requests": "Every list_sailings/inspect_sailing/get_shipment request with identical name+arguments after its first occurrence, regardless acceptance.",
                   "consecutive_information_repeats": "Identical information request immediately after the same preceding ActionRequest; intervening other requests break consecutiveness.",
                   "optimal_booking": "An accepted booking whose terminal Shipment vessel is among the frozen authored-world optimal_eligible_ids. Unbooked is false; missing evidence is unknown.",
                   "status_inspection_before_notification": "Successful get_shipment on the same shipment before its first accepted notification. No accepted notification is not applicable, separately counted.",
                   "valid_notification": "Accepted notification evidence agrees with terminal Customer.last_update and Shipment status.",
                   "scope": "Descriptive evidence from designed scenarios. Counts of observed prefixes on failures remain observed counts; missing logs are never imputed as zeros. No IID or causal-effect inference."}}
    base.write_json(output / "process-cell-summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_root", type=Path)
    parser.add_argument("--skill-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = report(args.baseline_root, args.skill_root, args.output)
    print(json.dumps({k: summary[k] for k in ("planned_n", "ocel_logs", "complete")}, indent=2))
