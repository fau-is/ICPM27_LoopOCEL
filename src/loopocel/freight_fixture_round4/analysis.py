"""OCEL-only queries: coverage, the three business-object associations, and
detection of returned descriptions that differ from recorded business state.

This module reads a decoded OCEL 2.0 log and nothing else. It imports neither
the fixture harness nor the converter, and it never consults a run oracle. It is
therefore usable unchanged on the round-one witness and the round-three corpus.

What the staleness query can and cannot say: it reports that a returned
description *differs* from the independently recorded state of the same business
object at a given time. It cannot distinguish a stale description from a wrong
one, and a difference is never evidence about what a model did with the input.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json

NINE_CLASSES = ("ActionRequest", "ActionResult", "Execution", "History", "Instruction",
                "ProcessObject", "Prompt", "Response", "Turn")
SIXTEEN_RELATIONS = ("actOn", "describesObject", "hasActionRequest", "hasActionResult",
                     "hasExecution", "hasHistory", "hasInstruction", "hasNextTurn",
                     "hasPrompt", "hasResponse", "hasSourceActionResult", "hasSourcePrompt",
                     "hasSourceResponse", "producesResult", "resultOf", "targetsObject")
CHANGE_EVENT_TYPES = ("ProcessObject.Created", "ProcessObject.StateChanged")
FOURTEEN_EVENT_TYPES = ("ActionRequest.Dispatched", "ActionRequest.Rejected",
                        "ActionResult.Received", "Execution.Finished", "Execution.Started",
                        "History.Assembled", "Instruction.Registered", "ProcessObject.Created",
                        "ProcessObject.StateChanged", "Prompt.Submitted", "Response.Received",
                        "Turn.Failed", "Turn.Finished", "Turn.Started")


class QueryError(ValueError):
    """The log does not carry the evidence this query requires."""


def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise QueryError(f"Timestamp lacks a timezone: {value}")
    return parsed.astimezone(timezone.utc)


class Log:
    """Indexed read-only view over a decoded OCEL 2.0 log."""

    def __init__(self, ocel: dict):
        self.objects = {}
        for obj in ocel["objects"]:
            if obj["id"] in self.objects:
                raise QueryError(f"Duplicate object identity: {obj['id']}")
            self.objects[obj["id"]] = obj
        self.out = defaultdict(lambda: defaultdict(list))
        self.into = defaultdict(lambda: defaultdict(list))
        for oid, obj in self.objects.items():
            for rel in obj.get("relationships", []):
                target = rel["objectId"]
                if target not in self.objects:
                    raise QueryError(f"Dangling relationship: {oid} -> {target}")
                self.out[oid][rel["qualifier"]].append(target)
                self.into[target][rel["qualifier"]].append(oid)
        self.events = list(ocel["events"])
        self.subject_events = defaultdict(list)
        self.change_events = defaultdict(list)
        for event in self.events:
            subjects = [rel["objectId"] for rel in event.get("relationships", [])
                        if rel["qualifier"] == "subject"]
            for subject in subjects:
                self.subject_events[subject, event["type"]].append(event)
                if event["type"] in CHANGE_EVENT_TYPES:
                    self.change_events[subject].append(event)
        for events in self.change_events.values():
            events.sort(key=lambda event: _utc(event["time"]))

    def type_of(self, oid: str) -> str:
        return self.objects[oid]["type"]

    def ids_of_type(self, typ: str) -> list[str]:
        return [oid for oid, obj in self.objects.items() if obj["type"] == typ]

    def payload(self, oid: str) -> dict:
        attrs = [a for a in self.objects[oid].get("attributes", []) if a["name"] == "payload"]
        if not attrs:
            raise QueryError(f"Object without a payload attribute: {oid}")
        latest = max(attrs, key=lambda a: _utc(a["time"]))
        value = json.loads(latest["value"])
        if not isinstance(value, dict):
            raise QueryError(f"Payload does not decode to an object: {oid}")
        return value

    def state_versions(self, oid: str) -> list[tuple[datetime, dict]]:
        versions = [(_utc(a["time"]), json.loads(a["value"]))
                    for a in self.objects[oid].get("attributes", []) if a["name"] == "state"]
        versions.sort(key=lambda row: row[0])
        return versions

    def state_at(self, oid: str, when: datetime):
        """Latest recorded state version of `oid` at or before `when`."""
        chosen = None
        for time, state in self.state_versions(oid):
            if time <= when:
                chosen = (time, state)
        return chosen

    def sole_event(self, oid: str, typ: str) -> dict:
        found = self.subject_events.get((oid, typ), [])
        if len(found) != 1:
            raise QueryError(f"Expected exactly one {typ} event for {oid}; found {len(found)}")
        return found[0]


def coverage(ocel: dict) -> dict:
    """Classes, relation qualifiers and event types exercised by one log."""
    log = Log(ocel)
    classes = {obj["type"] for obj in log.objects.values()}
    relations = {rel["qualifier"] for obj in log.objects.values()
                 for rel in obj.get("relationships", [])}
    event_types = {event["type"] for event in log.events}
    unknown_classes = sorted(classes - set(NINE_CLASSES))
    unknown_relations = sorted(relations - set(SIXTEEN_RELATIONS))
    if unknown_classes:
        raise QueryError(f"Object types outside the nine classes: {unknown_classes}")
    if unknown_relations:
        raise QueryError(f"Relation qualifiers outside the sixteen: {unknown_relations}")
    return {
        "classes_exercised": sorted(classes),
        "classes_unexercised": sorted(set(NINE_CLASSES) - classes),
        "classes": f"{len(classes)}/{len(set(NINE_CLASSES))}",
        "relations_exercised": sorted(relations),
        "relations_unexercised": sorted(set(SIXTEEN_RELATIONS) - relations),
        "relations": f"{len(relations)}/{len(set(SIXTEEN_RELATIONS))}",
        "baseline_event_types_exercised": sorted(event_types & set(FOURTEEN_EVENT_TYPES)),
        "baseline_event_types_unexercised": sorted(set(FOURTEEN_EVENT_TYPES) - event_types),
        "baseline_event_types": f"{len(event_types & set(FOURTEEN_EVENT_TYPES))}/"
                               f"{len(set(FOURTEEN_EVENT_TYPES))}",
        "extension_event_types": sorted(event_types - set(FOURTEEN_EVENT_TYPES)),
    }


def three_associations(ocel: dict) -> dict:
    """Per request: requested targets, actual involvement, returned descriptions."""
    log = Log(ocel)
    results_by_request = defaultdict(list)
    for rid in log.ids_of_type("ActionResult"):
        for request in log.out[rid]["resultOf"]:
            results_by_request[request].append(rid)
    rows = []
    for aid in sorted(log.ids_of_type("ActionRequest")):
        executions = sorted(log.out[aid]["hasExecution"])
        targets = sorted(set(log.out[aid]["targetsObject"]))
        acted = sorted({o for eid in executions for o in log.out[eid]["actOn"]})
        described = sorted({o for rid in results_by_request[aid]
                            for o in log.out[rid]["describesObject"]})
        rows.append({"request": aid, "action": log.payload(aid).get("name"),
                     "executions": executions,
                     "targetsObject": targets, "actOn": acted, "describesObject": described,
                     "differ": not (targets == acted == described),
                     "targets_without_involvement": sorted(set(targets) - set(acted)),
                     "described_without_target": sorted(set(described) - set(targets)),
                     "involved_without_description": sorted(set(acted) - set(described))})
    return {"requests": len(rows), "requests_with_differing_sets": sum(r["differ"] for r in rows),
            "rows": rows,
            "scope": ("targetsObject, actOn and describesObject are independent assertions; "
                      "none is inferred from another.")}


def admissions(log: Log) -> dict[str, list[dict]]:
    """Prompts that admit each ActionResult, with the qualifier path.

    Direct admission is Prompt hasActionResult. Historical admission is Prompt
    hasHistory / History hasSourceActionResult. Whole-source Prompt reuse
    (History hasSourcePrompt) carries the admissions of the sourced Prompt.
    """
    direct = defaultdict(list)
    for pid in log.ids_of_type("Prompt"):
        for rid in log.out[pid]["hasActionResult"]:
            direct[pid].append((rid, ["hasActionResult"]))
        for hid in log.out[pid]["hasHistory"]:
            for rid in log.out[hid]["hasSourceActionResult"]:
                direct[pid].append((rid, ["hasHistory", "hasSourceActionResult"]))

    resolved: dict[str, list[tuple[str, list[str]]]] = {}

    def resolve(pid: str, active: tuple[str, ...]) -> list[tuple[str, list[str]]]:
        if pid in active:
            raise QueryError(f"Cyclic Prompt provenance at {pid}")
        if pid in resolved:
            return resolved[pid]
        found = list(direct[pid])
        for hid in log.out[pid]["hasHistory"]:
            for source in log.out[hid]["hasSourcePrompt"]:
                for rid, path in resolve(source, active + (pid,)):
                    found.append((rid, ["hasHistory", "hasSourcePrompt"] + path))
        resolved[pid] = found
        return found

    by_result: dict[str, list[dict]] = defaultdict(list)
    for pid in log.ids_of_type("Prompt"):
        seen = {}
        for rid, path in resolve(pid, ()):
            # Keep the shortest evidence path when a result is admitted more than once.
            if rid not in seen or len(path) < len(seen[rid]):
                seen[rid] = path
        for rid, path in seen.items():
            by_result[rid].append({"prompt": pid, "path": path})
    return by_result


def _described_items(log: Log, rid: str) -> dict[str, list[dict]]:
    data = log.payload(rid).get("data")
    if not isinstance(data, dict):
        return {}
    items = data.get("objects")
    if not isinstance(items, list):
        return {}
    by_object = defaultdict(list)
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            by_object[item["id"]].append(item)
    return by_object


def _compare(item: dict, state: dict) -> tuple[list[dict], list[str]]:
    """Attributes of a returned item that differ from a recorded state version."""
    differences, incomparable = [], []
    for name, described in item.items():
        if name == "id":
            continue
        if name not in state:
            incomparable.append(name)
        elif state[name] != described:
            differences.append({"attribute": name, "described": described,
                                "recorded": state[name]})
    return differences, incomparable


def stale_descriptions(ocel: dict) -> dict:
    """Returned descriptions versus independently recorded business state.

    For every ActionResult r and every ProcessObject o that r both describes
    (`describesObject`) and carries a returned item for, compare each described
    attribute with o's recorded state at (a) the `ActionResult.Received` time of
    r and (b) the `Prompt.Submitted` time of every Prompt admitting r.
    """
    log = Log(ocel)
    admitted_by = admissions(log)
    receptions, admission_rows = [], []
    for rid in sorted(log.ids_of_type("ActionResult")):
        items = _described_items(log, rid)
        described_objects = set(log.out[rid]["describesObject"])
        received = log.sole_event(rid, "ActionResult.Received")
        received_at = _utc(received["time"])
        for oid in sorted(described_objects & set(items)):
            if log.type_of(oid) != "ProcessObject":
                raise QueryError(f"describesObject target is not a ProcessObject: {rid} -> {oid}")
            for item in items[oid]:
                at_reception = log.state_at(oid, received_at)
                row = {"result": rid, "object": oid, "event": received["id"],
                       "time": received["time"]}
                if at_reception is None:
                    row.update(comparable=False,
                               reason="no recorded state version at or before reception")
                    receptions.append(row)
                    reception_differs = None
                else:
                    differences, incomparable = _compare(item, at_reception[1])
                    row.update(comparable=True, state_version=at_reception[0].isoformat(),
                               differs=bool(differences), differences=differences,
                               attributes_not_recorded=incomparable)
                    receptions.append(row)
                    reception_differs = bool(differences)
                for admission in sorted(admitted_by.get(rid, []), key=lambda a: a["prompt"]):
                    submitted = log.sole_event(admission["prompt"], "Prompt.Submitted")
                    submitted_at = _utc(submitted["time"])
                    at_admission = log.state_at(oid, submitted_at)
                    arow = {"result": rid, "object": oid, "prompt": admission["prompt"],
                            "path": admission["path"], "event": submitted["id"],
                            "time": submitted["time"]}
                    if at_admission is None:
                        arow.update(comparable=False,
                                    reason="no recorded state version at or before admission")
                        admission_rows.append(arow)
                        continue
                    later_differences, later_incomparable = _compare(item, at_admission[1])
                    arow.update(comparable=True,
                                state_version=at_admission[0].isoformat(),
                                differs=bool(later_differences),
                                differences=later_differences,
                                attributes_not_recorded=later_incomparable,
                                differed_at_reception=reception_differs,
                                became_outdated=bool(later_differences)
                                and reception_differs is False,
                                changed_by_execution=_changed_by_execution(
                                    log, oid, received_at, submitted_at))
                    admission_rows.append(arow)
    differing_admissions = [row for row in admission_rows if row.get("differs")]
    return {
        "result_object_pairs": len(receptions),
        "pairs_differing_at_reception": sum(bool(r.get("differs")) for r in receptions),
        "admission_pairs": len(admission_rows),
        "admission_pairs_differing": len(differing_admissions),
        "admission_pairs_became_outdated": sum(bool(r.get("became_outdated"))
                                               for r in admission_rows),
        "became_outdated_without_execution": sum(
            bool(r.get("became_outdated")) and r.get("changed_by_execution") is False
            for r in admission_rows),
        "became_outdated_with_execution": sum(
            bool(r.get("became_outdated")) and r.get("changed_by_execution") is True
            for r in admission_rows),
        "incomparable_receptions": sum(not r.get("comparable", False) for r in receptions),
        "incomparable_admissions": sum(not r.get("comparable", False) for r in admission_rows),
        "receptions": receptions,
        "differing_admissions": differing_admissions,
        "scope": ("The query reports that a returned description differs from the recorded "
                  "state of the same object at a stated time. It cannot separate a stale "
                  "description from a wrong one, and admission is not model use."),
    }


def _changed_by_execution(log: Log, oid: str, after: datetime, until: datetime):
    """Whether the intervening state changes of `oid` carry an Execution.

    A change event reports the latest state version at or before its own time.
    Events whose reported version lies in (after, until] are the intervening
    ones. Returns True when they all carry an `execution` participant, False
    when none does, and None when there is no such event or the evidence is
    mixed.
    """
    flags = set()
    for event in log.change_events.get(oid, []):
        reported = log.state_at(oid, _utc(event["time"]))
        if reported is None or not after < reported[0] <= until:
            continue
        flags.add(any(rel["qualifier"] == "execution"
                      for rel in event.get("relationships", [])))
    if len(flags) != 1:
        return None
    return flags.pop()
