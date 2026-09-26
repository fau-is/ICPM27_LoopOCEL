"""Independent checks over the round-four fixture record, plus fault injection.

Nothing here imports the fixture harness or the converter. The OCEL log, the two
business audit journals and (only for the generic oracle comparison performed by
the round-one verifier) the run oracle are read as data after decoding.

Every check returns a receipt with `passed` and the evidence it used. Failures
are explicit errors or explicit `passed: false` rows, never assertions.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopocel.freight_fixture_round4.analysis import (  # noqa: E402
    CHANGE_EVENT_TYPES, Log, _utc)


class CheckError(ValueError):
    """The record violates a declared contract of this round's profile."""


def read_journal(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _subject(event: dict) -> str:
    subjects = [rel["objectId"] for rel in event.get("relationships", [])
                if rel["qualifier"] == "subject"]
    if len(subjects) != 1:
        raise CheckError(f"Event needs exactly one subject: {event['id']}")
    return subjects[0]


def _participants(event: dict, qualifier: str) -> list[str]:
    return [rel["objectId"] for rel in event.get("relationships", [])
            if rel["qualifier"] == qualifier]


def turn_outcomes(ocel: dict) -> dict:
    """Every Turn has a start, one terminal occurrence, and matching output."""
    log = Log(ocel)
    rows = []
    for tid in sorted(log.ids_of_type("Turn")):
        started = len(log.subject_events.get((tid, "Turn.Started"), []))
        finished = len(log.subject_events.get((tid, "Turn.Finished"), []))
        failed = len(log.subject_events.get((tid, "Turn.Failed"), []))
        responses = log.out[tid]["hasResponse"]
        prompts = log.out[tid]["hasPrompt"]
        submitted = sum(len(log.subject_events.get((pid, "Prompt.Submitted"), []))
                        for pid in prompts)
        rows.append({
            "turn": tid, "started": started, "finished": finished, "failed": failed,
            "responses": len(responses), "prompts": len(prompts),
            "prompt_submissions": submitted,
            "passed": (started == 1 and len(prompts) == 1 and submitted == 1
                       and finished + failed == 1
                       and len(responses) == (1 if finished else 0)),
        })
    failed_turns = [row["turn"] for row in rows if row["failed"]]
    continuations = {}
    for tid in failed_turns:
        successors = log.out[tid]["hasNextTurn"]
        continuations[tid] = {
            "successors": successors,
            "evidenced_continuation": bool(successors) and all(
                log.out[s]["hasResponse"] for s in successors),
        }
    return {"passed": bool(rows) and all(row["passed"] for row in rows)
            and all(row["evidenced_continuation"] for row in continuations.values()),
            "turns": len(rows), "failed_turns": failed_turns,
            "failed_turn_continuations": continuations, "rows": rows,
            "scope": ("A failed Turn has a Prompt and no Response; a finished Turn has exactly "
                      "one Response. Each failed Turn must have an evidenced continuation.")}


def request_disposition(ocel: dict) -> dict:
    """Dispatch/rejection is re-derived from the schema recorded in the Prompt."""
    from jsonschema import Draft7Validator
    log = Log(ocel)
    rows = []
    for aid in sorted(log.ids_of_type("ActionRequest")):
        dispatched = len(log.subject_events.get((aid, "ActionRequest.Dispatched"), []))
        rejected = len(log.subject_events.get((aid, "ActionRequest.Rejected"), []))
        executions = log.out[aid]["hasExecution"]
        payload = log.payload(aid)
        proposal = {"name": payload.get("name"), "arguments": payload.get("arguments")}
        responses = log.into[aid]["hasActionRequest"]
        if len(responses) != 1:
            raise CheckError(f"ActionRequest without one source Response: {aid}")
        turns = log.into[responses[0]]["hasResponse"]
        if len(turns) != 1:
            raise CheckError(f"Response without one owning Turn: {responses[0]}")
        prompts = log.out[turns[0]]["hasPrompt"]
        if len(prompts) != 1:
            raise CheckError(f"Turn without one Prompt: {turns[0]}")
        parameters = log.payload(prompts[0]).get("parameters", {})
        declared = parameters.get("response_format", {}).get("json_schema", {}).get("schema")
        if declared is None:
            raise CheckError(f"No declared action schema in {prompts[0]}")
        errors = [error.message for error in Draft7Validator(declared).iter_errors(proposal)]
        rows.append({
            "request": aid, "action": proposal["name"], "dispatched": dispatched,
            "rejected": rejected, "executions": len(executions),
            "schema_valid": not errors, "schema_error_count": len(errors),
            "prompt": prompts[0],
            "passed": (dispatched + rejected == 1
                       and (dispatched == 1) == (not errors)
                       and (len(executions) >= 1 if dispatched else len(executions) == 0)),
        })
    return {"passed": bool(rows) and all(row["passed"] for row in rows),
            "requests": len(rows),
            "rejected_before_dispatch": [row["request"] for row in rows if row["rejected"]],
            "rows": rows,
            "scope": ("The declared action space is the response_format schema recorded in the "
                      "Prompt; rejection before dispatch must coincide with schema invalidity "
                      "and must have no Execution.")}


def _version_reported_by(log: Log, event: dict, oid: str):
    return log.state_at(oid, _utc(event["time"]))


def state_change_provenance(ocel: dict, agent_journal: Path, exogenous_journal: Path) -> dict:
    """Every recorded business-state version traces to independent evidence."""
    log = Log(ocel)
    agent_rows = read_journal(agent_journal)
    exogenous_rows = read_journal(exogenous_journal)
    agent_by_execution = {}
    for row in agent_rows:
        if row["execution_id"] in agent_by_execution:
            raise CheckError(f"Duplicate agent journal execution: {row['execution_id']}")
        agent_by_execution[row["execution_id"]] = row

    version_rows, matched = [], defaultdict(list)
    for oid in sorted(log.ids_of_type("ProcessObject")):
        versions = log.state_versions(oid)
        reported = {}
        for event in log.change_events.get(oid, []):
            found = _version_reported_by(log, event, oid)
            if found is None:
                raise CheckError(f"Change event before any state version: {event['id']}")
            if found[0] in reported:
                raise CheckError(f"Two change events report one state version of {oid}")
            reported[found[0]] = event
        payload_times = {_utc(a["time"]) for a in log.objects[oid].get("attributes", [])
                         if a["name"] == "payload"}
        for position, (time, state) in enumerate(versions):
            event = reported.get(time)
            row = {"object": oid, "version": time.isoformat(), "position": position,
                   "event": event["id"] if event else None,
                   "event_type": event["type"] if event else None}
            if event is None:
                row.update(kind="registration",
                           passed=position == 0 and time in payload_times)
                if not row["passed"]:
                    row["reason"] = ("only an object's first version may be a registration "
                                     "snapshot recorded with its payload")
                version_rows.append(row)
                continue
            executions = _participants(event, "execution")
            if len(executions) > 1:
                raise CheckError(f"More than one Execution participant: {event['id']}")
            if executions:
                journal = agent_by_execution.get(executions[0])
                row.update(kind="agent_execution", execution=executions[0],
                           passed=bool(journal) and journal["after"].get(oid) == state
                           and journal["before"].get(oid) != state)
                if not row["passed"]:
                    row["reason"] = "no agent journal row produces this version"
            else:
                candidates = [r for r in exogenous_rows
                              if r["after"].get(oid) == state and r["before"].get(oid) != state]
                row.update(kind="exogenous", candidates=[r["execution_id"] for r in candidates],
                           passed=len(candidates) == 1)
                if candidates:
                    matched[candidates[0]["execution_id"]].append((time, oid, state))
                if not row["passed"]:
                    row["reason"] = "no single exogenous journal row produces this version"
            version_rows.append(row)

    transition_rows = []
    for row in exogenous_rows:
        label = row["execution_id"]
        changed = sorted(oid for oid, state in row["after"].items()
                         if row["before"].get(oid) != state)
        pairs = sorted(matched.get(label, []), key=lambda entry: entry[0])
        detail = {"transition": label, "name": row["name"], "arguments": row["arguments"],
                  "outcome": row["outcome"], "journal_changed": changed,
                  "ocel_changed": sorted(oid for _, oid, _ in pairs),
                  "label_is_not_an_object": label not in log.objects}
        if not pairs:
            detail.update(passed=False, reason="no OCEL state version matches this transition")
            transition_rows.append(detail)
            continue
        first, last = pairs[0][0], pairs[-1][0]
        before_ok, after_ok = [], []
        for oid in sorted(log.ids_of_type("ProcessObject")):
            earlier = [(t, s) for t, s in log.state_versions(oid) if t < first]
            expected_before = row["before"].get(oid)
            if earlier:
                before_ok.append(earlier[-1][1] == expected_before)
            else:
                before_ok.append(expected_before is None)
            at_end = log.state_at(oid, last)
            expected_after = row["after"].get(oid)
            if at_end is not None and expected_after is not None:
                after_ok.append(at_end[1] == expected_after)
            else:
                after_ok.append(at_end is None and expected_after is None)
        detail.update(world_before_matches=all(before_ok), world_after_matches=all(after_ok),
                      passed=(detail["ocel_changed"] == changed and all(before_ok)
                              and all(after_ok) and detail["label_is_not_an_object"]))
        transition_rows.append(detail)

    execution_ids = set(log.ids_of_type("Execution"))
    coverage = (set(agent_by_execution) == execution_ids
                and len(agent_rows) == len(execution_ids))
    # Registration snapshots are written at one capture boundary, so they all
    # share one timestamp, which is also the earliest recorded version. A
    # mid-run creation whose change event was deleted therefore cannot pass as
    # a registration snapshot.
    registration_times = {row["version"] for row in version_rows
                          if row["kind"] == "registration"}
    earliest = min((row["version"] for row in version_rows), default=None)
    single_registration_boundary = (len(registration_times) == 1
                                    and earliest in registration_times)
    exogenous_versions = sum(row["kind"] == "exogenous" for row in version_rows)
    return {"passed": (bool(version_rows) and all(row["passed"] for row in version_rows)
                       and bool(transition_rows)
                       and all(row["passed"] for row in transition_rows)
                       and coverage and single_registration_boundary
                       and exogenous_versions > 0),
            "state_versions": len(version_rows),
            "exogenous_versions": exogenous_versions,
            "agent_journal_covers_executions": coverage,
            "single_registration_boundary": single_registration_boundary,
            "registration_times": sorted(registration_times),
            "exogenous_transitions": transition_rows,
            "rows": version_rows,
            "scope": ("Each state version is a registration snapshot, an agent execution "
                      "journalled in service.jsonl, or an exogenous transition journalled "
                      "separately with no Execution participant.")}


def result_journal(ocel: dict, agent_journal: Path) -> dict:
    """Returned data equals the business service's own journalled result."""
    log = Log(ocel)
    rows_by_execution = {row["execution_id"]: row for row in read_journal(agent_journal)}
    rows = []
    for rid in sorted(log.ids_of_type("ActionResult")):
        data = log.payload(rid).get("data")
        executions = log.into[rid]["producesResult"]
        requests = log.out[rid]["resultOf"]
        if len(requests) != 1:
            raise CheckError(f"ActionResult without exactly one resultOf: {rid}")
        if len(executions) > 1:
            raise CheckError(f"ActionResult with several producing Executions: {rid}")
        if executions:
            journal = rows_by_execution.get(executions[0])
            rows.append({"result": rid, "kind": "execution_result",
                         "execution": executions[0],
                         "passed": bool(journal) and journal["result"] == data})
        else:
            described = log.out[rid]["describesObject"]
            rows.append({"result": rid, "kind": "request_level_feedback",
                         "request": requests[0],
                         "describes": sorted(described),
                         "executions_of_request": sorted(log.out[requests[0]]["hasExecution"]),
                         "passed": not described
                         and not log.out[requests[0]]["hasExecution"]})
    return {"passed": bool(rows) and all(row["passed"] for row in rows),
            "results": len(rows), "rows": rows,
            "scope": ("Execution-sourced results must equal the journalled service result; a "
                      "result without a producing Execution must be request-level feedback "
                      "whose request has no Execution.")}


def carry_forward_history(ocel: dict) -> dict:
    """The declared carry-forward policy, checked from the log alone.

    Prompt 1 admits Instruction only. Every later Prompt carries forward the
    first Prompt through `hasSourcePrompt` plus every Response and ActionResult
    already received, either directly or through its History, with no item
    placed twice and nothing invented.
    """
    log = Log(ocel)
    prompts = sorted(log.ids_of_type("Prompt"),
                     key=lambda pid: _utc(log.sole_event(pid, "Prompt.Submitted")["time"]))
    reception = {}
    for oid in log.ids_of_type("Response"):
        reception[oid] = _utc(log.sole_event(oid, "Response.Received")["time"])
    for oid in log.ids_of_type("ActionResult"):
        reception[oid] = _utc(log.sole_event(oid, "ActionResult.Received")["time"])
    rows = []
    for position, pid in enumerate(prompts):
        submitted = _utc(log.sole_event(pid, "Prompt.Submitted")["time"])
        direct = set(log.out[pid]["hasActionResult"])
        histories = log.out[pid]["hasHistory"]
        sourced_prompts, sourced_content = set(), set()
        for hid in histories:
            sourced_prompts.update(log.out[hid]["hasSourcePrompt"])
            sourced_content.update(log.out[hid]["hasSourceResponse"])
            sourced_content.update(log.out[hid]["hasSourceActionResult"])
        available = {oid for oid, when in reception.items() if when < submitted}
        row = {"prompt": pid, "position": position, "histories": sorted(histories),
               "direct_results": sorted(direct), "sourced_prompts": sorted(sourced_prompts),
               "sourced_content": sorted(sourced_content),
               "available": len(available),
               "missing": sorted(available - direct - sourced_content),
               "invented": sorted((direct | sourced_content) - available),
               "placed_twice": sorted(direct & sourced_content)}
        if position == 0:
            row.update(kind="initial",
                       passed=not histories and not direct and not available)
        else:
            row.update(kind="carry_forward",
                       passed=(sourced_prompts == {prompts[0]} and not row["missing"]
                               and not row["invented"] and not row["placed_twice"]))
        rows.append(row)
    reuse = defaultdict(list)
    for pid in prompts:
        for hid in log.out[pid]["hasHistory"]:
            reuse[hid].append(pid)
    reused = {hid: used for hid, used in reuse.items() if len(used) > 1}
    assembly = {hid: len(log.subject_events.get((hid, "History.Assembled"), []))
                for hid in log.ids_of_type("History")}
    return {"passed": bool(rows) and all(row["passed"] for row in rows)
            and all(count == 1 for count in assembly.values()),
            "prompts": len(rows), "reused_histories": reused,
            "history_assembly_events": assembly, "rows": rows,
            "scope": ("Append-only carry-forward with whole-source reuse of the first Prompt; "
                      "a History is assembled once and may be used by several Prompts.")}


# ---------------------------------------------------------------------------
# Fault injection


def _first(objects, predicate):
    for obj in objects:
        if predicate(obj):
            return obj
    return None


def _payload(obj):
    attr = max((a for a in obj["attributes"] if a["name"] == "payload"),
               key=lambda a: _utc(a["time"]))
    return attr, json.loads(attr["value"])


def _drop_edge(obj, qualifier, target=None):
    for index, edge in enumerate(obj.get("relationships", [])):
        if edge["qualifier"] == qualifier and (target is None or edge["objectId"] == target):
            del obj["relationships"][index]
            return True
    return False


def _mutations(ocel: dict, log: Log) -> dict:
    """Mutations specific to this round's new content. Each returns a copy."""
    exogenous_events = [event for event in ocel["events"]
                        if event["type"] in CHANGE_EVENT_TYPES
                        and not _participants(event, "execution")]
    if not exogenous_events:
        raise CheckError("No exogenous state-change event to corrupt")
    failed = [_subject(event) for event in ocel["events"] if event["type"] == "Turn.Failed"]
    rejected = [_subject(event) for event in ocel["events"]
                if event["type"] == "ActionRequest.Rejected"]
    if not failed or not rejected:
        raise CheckError("The fixture must contain a failed Turn and a rejected request")
    stale, subject = "result:1.1", "sailing:X"
    if stale not in log.objects or subject not in log.objects:
        raise CheckError(f"This mutation set expects {stale} and {subject} in the log")
    target = next((event for event in exogenous_events
                   if event["type"] == "ProcessObject.StateChanged"
                   and _subject(event) == subject), None)
    if target is None:
        raise CheckError(f"No exogenous StateChanged event for {subject}")
    erased_version = log.state_at(subject, _utc(target["time"]))
    if erased_version is None:
        raise CheckError(f"No state version reported by {target['id']}")
    built = {}

    def delete_exogenous_state_changed_event():
        changed = deepcopy(ocel)
        changed["events"] = [event for event in changed["events"] if event["id"] != target["id"]]
        return changed

    def erase_exogenous_change():
        """Remove both the event and the state version it reported."""
        changed = delete_exogenous_state_changed_event()
        obj = _first(changed["objects"], lambda o: o["id"] == subject)
        obj["attributes"] = [a for a in obj["attributes"]
                             if not (a["name"] == "state"
                                     and _utc(a["time"]) == erased_version[0])]
        return changed

    def attribute_exogenous_change_to_agent_execution():
        changed = deepcopy(ocel)
        execution = sorted(log.ids_of_type("Execution"))[0]
        for event in changed["events"]:
            if event["id"] == target["id"]:
                event["relationships"].append({"objectId": execution, "qualifier": "execution"})
                return changed
        raise CheckError("No exogenous change event found")

    def fabricate_execution_for_predispatch_rejected_request():
        changed = deepcopy(ocel)
        request = rejected[0]
        template = _first(changed["objects"], lambda o: o["type"] == "Execution")
        fabricated = deepcopy(template)
        fabricated["id"] = "execution:fabricated"
        fabricated["relationships"] = [{"objectId": "sailing:X", "qualifier": "actOn"}]
        changed["objects"].append(fabricated)
        _first(changed["objects"], lambda o: o["id"] == request)["relationships"].append(
            {"objectId": "execution:fabricated", "qualifier": "hasExecution"})
        return changed

    def overwrite_stale_result_with_current_value():
        """Rewrite the earlier listing to the value the world holds later."""
        changed = deepcopy(ocel)
        obj = _first(changed["objects"], lambda o: o["id"] == stale)
        attr, payload = _payload(obj)
        current = log.state_versions(subject)[-1][1]
        replaced = False
        for item in payload["data"]["objects"]:
            if item["id"] == subject:
                item["capacity"] = current["capacity"]
                replaced = True
        if not replaced:
            raise CheckError(f"{stale} does not return an item for {subject}")
        attr["value"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return changed

    def add_response_to_failed_turn():
        changed = deepcopy(ocel)
        turn = failed[0]
        template = _first(changed["objects"], lambda o: o["type"] == "Response")
        fabricated = deepcopy(template)
        fabricated["id"] = "response:fabricated"
        fabricated["relationships"] = []
        changed["objects"].append(fabricated)
        _first(changed["objects"], lambda o: o["id"] == turn)["relationships"].append(
            {"objectId": "response:fabricated", "qualifier": "hasResponse"})
        return changed

    def drop_hasSourcePrompt_edge():
        changed = deepcopy(ocel)
        for obj in changed["objects"]:
            if obj["type"] == "History" and _drop_edge(obj, "hasSourcePrompt"):
                return changed
        raise CheckError("No hasSourcePrompt edge found")

    def remove_prompt_source_from_history():
        changed = drop_hasSourcePrompt_edge()
        for obj in changed["objects"]:
            if obj["type"] == "History":
                attr, payload = _payload(obj)
                if any(source.startswith("prompt:") for source in payload["sources"]):
                    payload["sources"] = [s for s in payload["sources"]
                                          if not s.startswith("prompt:")]
                    attr["value"] = json.dumps(payload, ensure_ascii=False,
                                               separators=(",", ":"))
                    return changed
        raise CheckError("No History sourcing a Prompt found")

    for name, builder in (
            ("delete_exogenous_state_changed_event", delete_exogenous_state_changed_event),
            ("erase_exogenous_change", erase_exogenous_change),
            ("attribute_exogenous_change_to_agent_execution",
             attribute_exogenous_change_to_agent_execution),
            ("fabricate_execution_for_predispatch_rejected_request",
             fabricate_execution_for_predispatch_rejected_request),
            ("overwrite_stale_result_with_current_value",
             overwrite_stale_result_with_current_value),
            ("add_response_to_failed_turn", add_response_to_failed_turn),
            ("drop_hasSourcePrompt_edge", drop_hasSourcePrompt_edge),
            ("remove_prompt_source_from_history", remove_prompt_source_from_history)):
        built[name] = builder()
    return built


def fault_injection(ocel: dict, oracle: dict, agent_journal: Path,
                    exogenous_journal: Path) -> dict:
    """Apply each corruption to an in-memory copy and run every detector."""
    from loopocel.freight_round1 import verify as r1verify
    from loopocel.freight_fixture_round4 import analysis

    log = Log(ocel)
    baseline_differing = analysis.stale_descriptions(ocel)["admission_pairs_differing"]

    def structural(changed):
        r1verify.reconstruct(changed)
        return None

    def report(name, receipt):
        return None if receipt["passed"] else f"{name} reports a violation"

    detectors = {
        "r1_structural_reconstruction": structural,
        "r1_oracle_comparison": lambda changed: report(
            "oracle comparison",
            r1verify.compare_to_oracle(r1verify.reconstruct(changed), oracle)),
        "r1_business_evidence": lambda changed: report(
            "business evidence", r1verify.business_evidence_check(changed, Path(agent_journal))),
        "turn_outcomes": lambda changed: report("turn outcomes", turn_outcomes(changed)),
        "request_disposition": lambda changed: report(
            "request disposition", request_disposition(changed)),
        "state_change_provenance": lambda changed: report(
            "state change provenance",
            state_change_provenance(changed, agent_journal, exogenous_journal)),
        "result_journal": lambda changed: report(
            "result journal", result_journal(changed, agent_journal)),
        "carry_forward_history": lambda changed: report(
            "carry-forward history", carry_forward_history(changed)),
        "staleness_query": lambda changed: None if analysis.stale_descriptions(
            changed)["admission_pairs_differing"] == baseline_differing
        else "differing-admission count changed",
    }
    rows = []
    for name, changed in _mutations(ocel, log).items():
        detected_by = []
        for detector, run in detectors.items():
            try:
                message = run(changed)
            except Exception as exc:                    # noqa: BLE001 - reported, not hidden
                message = f"{type(exc).__name__}: {exc}"
            if message is not None:
                detected_by.append({"check": detector, "signal": str(message)[:200]})
        rows.append({"mutation": name, "applied": True, "detected": bool(detected_by),
                     "detected_by": [row["check"] for row in detected_by],
                     "signals": detected_by})
    return {"passed": all(row["detected"] for row in rows), "mutations": len(rows),
            "rows": rows,
            "scope": ("Fault injection on in-memory copies only; the recorded evidence is "
                      "unchanged. A mutation counts as detected when at least one independent "
                      "check reports it.")}
