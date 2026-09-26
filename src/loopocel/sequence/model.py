"""Project recorded relations into Turn slices without inventing causal edges.

This reader is independent of the freight harness and consumes OCEL only.
Display order is a topological order of hasNextTurn, with time/ID tie breakers;
the tie breakers do not establish a relationship between independent Turns.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import datetime
import heapq
import json

CLASSES = ("Turn", "Prompt", "Response", "ProcessObject", "Instruction", "History",
           "ActionRequest", "Execution", "ActionResult")
PRESETS = {"response": ["Response"], "prompt-response": ["Prompt", "Response"],
           "prompt-response-process": ["Prompt", "Response", "ProcessObject"]}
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


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp requires timezone: {value}")
    return parsed.timestamp()


def payload(obj, at=None):
    candidates = [a for a in obj.get("attributes", []) if a["name"] == "payload"
                  and (at is None or timestamp(a["time"]) <= timestamp(at))]
    return max(candidates, key=lambda a: timestamp(a["time"]))["value"] if candidates else {}


def compile_log(log, log_id="log", source=None, metadata=None):
    """Return a self-contained, log-scoped projection index.

    Current-input and produced-result links are distinct from retained History.
    Event occurrence ownership follows lifecycle objects, never shared business
    objects or an interval bounded by Turn.Finished.
    """
    objects, events, out, warnings = {}, {}, defaultdict(lambda: defaultdict(list)), []
    for original in log["objects"]:
        obj = deepcopy(original)
        oid = obj["id"]
        if oid in objects:
            raise ValueError(f"Duplicate object ID: {oid}")
        if obj["type"] not in CLASSES:
            raise ValueError(f"Unsupported ontology class: {obj['type']}")
        for attr in obj.get("attributes", []):
            timestamp(attr["time"])
            if attr["name"] in ("payload", "state") and isinstance(attr["value"], str):
                attr["value"] = json.loads(attr["value"])
        objects[oid] = obj
    for oid, obj in objects.items():
        seen = set()
        for rel in obj.get("relationships", []):
            target, qual = rel["objectId"], rel["qualifier"]
            if target not in objects:
                raise ValueError(f"Dangling object reference: {oid} -> {target}")
            if (qual, target) in seen:
                raise ValueError(f"Duplicate relationship: {oid} {qual} {target}")
            seen.add((qual, target))
            if qual in RELATIONS and (obj["type"], objects[target]["type"]) != RELATIONS[qual]:
                raise ValueError(f"Wrong relationship domain/range: {oid} {qual} {target}")
            if qual not in RELATIONS:
                warnings.append(f"Unprojected O2O qualifier: {qual}")
            out[oid][qual].append(target)
    for original in log["events"]:
        event = deepcopy(original)
        eid = event["id"]
        if eid in events:
            raise ValueError(f"Duplicate event ID: {eid}")
        timestamp(event["time"])
        for rel in event.get("relationships", []):
            if rel["objectId"] not in objects:
                raise ValueError(f"Dangling event reference: {eid} -> {rel['objectId']}")
        events[eid] = event

    def walk(start, qualifiers):
        paths = [(start, [])]
        for qualifier in qualifiers:
            paths = [(target, edges + [{"source": node, "qualifier": qualifier, "target": target}])
                     for node, edges in paths for target in out[node][qualifier]]
        return paths

    turn_ids = [oid for oid, obj in objects.items() if obj["type"] == "Turn"]
    incoming = defaultdict(list)
    for tid in turn_ids:
        for nxt in out[tid]["hasNextTurn"]:
            incoming[nxt].append(tid)
    indegree = {tid: len(incoming[tid]) for tid in turn_ids}

    def first_time(oid):
        times = [a["time"] for a in objects[oid].get("attributes", [])]
        times += [e["time"] for e in events.values()
                  if any(r["objectId"] == oid for r in e.get("relationships", []))]
        return min(times, key=timestamp) if times else None

    first_times = {tid: first_time(tid) for tid in turn_ids}
    ready = [(timestamp(first_times[t]) if first_times[t] else 0, t)
             for t in turn_ids if not indegree[t]]
    heapq.heapify(ready)
    ordered = []
    while ready:
        _, tid = heapq.heappop(ready)
        ordered.append(tid)
        for nxt in out[tid]["hasNextTurn"]:
            indegree[nxt] -= 1
            if not indegree[nxt]:
                heapq.heappush(ready, (timestamp(first_times[nxt]) if first_times[nxt] else 0, nxt))
    if len(ordered) != len(turn_ids):
        raise ValueError("Cyclic hasNextTurn graph")
    if turn_ids and (sum(not incoming[t] for t in turn_ids) != 1 or
                     any(len(out[t]["hasNextTurn"]) > 1 or len(incoming[t]) > 1 for t in turn_ids)):
        warnings.append("Multiple or branching Turn chains: display order is not a total process order.")

    owner, lifecycle = {}, {}

    def own(oid, tid):
        if oid in owner and owner[oid] != tid:
            raise ValueError(f"Ambiguous lifecycle ownership: {oid}")
        owner[oid] = tid

    for tid in ordered:
        ids = {name: [] for name in CLASSES}
        ids["Turn"] = [tid]
        for qual, typ in (("hasPrompt", "Prompt"), ("hasResponse", "Response")):
            ids[typ] = list(out[tid][qual])
            if len(ids[typ]) > 1:
                raise ValueError(f"Multiple {typ} objects in Turn {tid}")
        ids["ActionRequest"] = [a for r in ids["Response"] for a in out[r]["hasActionRequest"]]
        ids["Execution"] = [e for a in ids["ActionRequest"] for e in out[a]["hasExecution"]]
        produced = {r for e in ids["Execution"] for r in out[e]["producesResult"]}
        produced.update(oid for oid, obj in objects.items() if obj["type"] == "ActionResult"
                        and any(a in ids["ActionRequest"] for a in out[oid]["resultOf"]))
        ids["ActionResult"] = sorted(produced)
        for values in ids.values():
            for oid in values:
                own(oid, tid)
        lifecycle[tid] = ids
    event_owners, owned_events = {}, defaultdict(list)
    for eid, event in events.items():
        owners = {owner[r["objectId"]] for r in event.get("relationships", [])
                  if r["objectId"] in owner}
        event_owners[eid] = sorted(owners)
        for tid in owners:
            owned_events[tid].append(eid)
    event_key = lambda eid: (timestamp(events[eid]["time"]), eid)
    turns = []
    for position, tid in enumerate(ordered, 1):
        ids = deepcopy(lifecycle[tid])
        event_ids = sorted(owned_events[tid], key=event_key)
        event_times = [events[e]["time"] for e in event_ids]
        all_times = event_times + [a["time"] for group in ids.values() for oid in group
                                  for a in objects[oid].get("attributes", [])]
        start = first_times[tid]
        end = max(all_times, key=timestamp) if all_times else start
        prompt_id = ids["Prompt"][0] if ids["Prompt"] else None
        instruction_ids = list(out[prompt_id]["hasInstruction"]) if prompt_id else []
        history_ids = list(out[prompt_id]["hasHistory"]) if prompt_id else []
        current_results = list(out[prompt_id]["hasActionResult"]) if prompt_id else []
        source_ids = list(dict.fromkeys(s for h in history_ids
                                       for q in ("hasSourcePrompt", "hasSourceResponse", "hasSourceActionResult")
                                       for s in out[h][q]))
        # IDs are read from explicit edges; layout gives presentation order only.
        ids["Instruction"], ids["History"] = instruction_ids, history_ids
        ids["ActionResult"] = list(dict.fromkeys(current_results + ids["ActionResult"]))
        active = {oid for group in ids.values() for oid in group}
        history = set(source_ids)
        po = {}

        def associate(role, qualifiers):
            for oid, path in walk(tid, qualifiers):
                item = po.setdefault(oid, {"id": oid, "roles": [], "paths": [],
                                           "change_event_ids": [], "state_at_end": None, "state_time": None})
                if role not in item["roles"]:
                    item["roles"].append(role)
                item["paths"].append({"role": role, "edges": path})
                if role == "history":
                    history.update(e["target"] for e in path[3:])
                    history.add(oid)
                else:
                    active.add(oid)

        associate("target", ["hasResponse", "hasActionRequest", "targetsObject"])
        associate("actOn", ["hasResponse", "hasActionRequest", "hasExecution", "actOn"])
        associate("produced_result", ["hasResponse", "hasActionRequest", "hasExecution",
                                      "producesResult", "describesObject"])
        associate("current_input", ["hasPrompt", "hasActionResult", "describesObject"])
        associate("history", ["hasPrompt", "hasHistory", "hasSourceActionResult", "describesObject"])
        associate("history", ["hasPrompt", "hasHistory", "hasSourceResponse",
                               "hasActionRequest", "targetsObject"])
        associate("history", ["hasPrompt", "hasHistory", "hasSourcePrompt",
                               "hasActionResult", "describesObject"])
        # Changes require occurrence evidence. actOn is deliberately not a write predicate.
        for eid in event_ids:
            event = events[eid]
            if event["type"] not in ("ProcessObject.Created", "ProcessObject.StateChanged"):
                continue
            for rel in event["relationships"]:
                oid = rel["objectId"]
                if rel["qualifier"] == "subject" and objects[oid]["type"] == "ProcessObject":
                    item = po.setdefault(oid, {"id": oid, "roles": [], "paths": [],
                                               "change_event_ids": [], "state_at_end": None, "state_time": None})
                    item["change_event_ids"].append(eid)
                    active.add(oid)
        for oid, item in po.items():
            states = [a for a in objects[oid].get("attributes", []) if a["name"] == "state"
                      and end is not None and timestamp(a["time"]) <= timestamp(end)]
            if states:
                state = max(states, key=lambda a: timestamp(a["time"]))
                item["state_at_end"], item["state_time"] = state["value"], state["time"]
        ids["ProcessObject"] = sorted(po)
        actions = []
        for aid in ids["ActionRequest"]:
            value = payload(objects[aid])
            exes = out[aid]["hasExecution"]
            results = list(dict.fromkeys(r for e in exes for r in out[e]["producesResult"]))
            results += [r for r in lifecycle[tid]["ActionResult"] if aid in out[r]["resultOf"] and r not in results]
            actions.append({"request_id": aid, "name": value.get("name"), "arguments": value.get("arguments", {}),
                            "execution_ids": list(exes), "result_ids": results,
                            "outcomes": [payload(objects[e], end).get("outcome", "unknown") for e in exes]})
        status = "response" if ids["Response"] else "missing_response"
        if actions:
            status = "rejected" if any("rejected" in a["outcomes"] for a in actions) else "executed"
        elif ids["Response"]:
            try:
                content = payload(objects[ids["Response"][0]])["message"]["content"]
                if json.loads(content).get("name") == "final":
                    status = "final"
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
        if any(events[e]["type"] == "Turn.Failed" for e in event_ids):
            status = "failed"
        layout = payload(objects[prompt_id]).get("layout", []) if prompt_id else []
        message_count = sum(len(payload(objects[i]).get("messages", [])) for i in instruction_ids)
        message_count += len(source_ids) + len(current_results)
        turns.append({"id": tid, "index": payload(objects[tid]).get("index"), "position": position,
                      "start_time": start, "end_time": end, "predecessor_ids": sorted(incoming[tid]),
                      "next_ids": list(out[tid]["hasNextTurn"]), "status": status,
                      "object_ids": ids, "active_object_ids": sorted(active),
                      "history_object_ids": sorted(history), "event_ids": event_ids,
                      "prompt": {"id": prompt_id, "layout": layout, "instruction_ids": instruction_ids,
                                 "history_ids": history_ids, "current_result_ids": current_results,
                                 "history_source_ids": source_ids, "message_count": message_count},
                      "actions": actions, "process_objects": [po[k] for k in sorted(po)]})
    return {"id": log_id, "label": log_id, "metadata": metadata or {}, "source": source or {},
            "objects": objects, "events": events, "turns": turns,
            "unassigned_event_ids": sorted((e for e, owners in event_owners.items() if not owners), key=event_key),
            "warnings": sorted(set(warnings))}


def project_view(compiled, query=None):
    """Select Turn slices using ANY/ALL pins, then project visible object lanes.

    ALL means every pin occurs in the same slice; it is not a claim that all pins
    participate in one event. Full-context mode keeps other Turns as context.
    """
    query = {"preset": "prompt-response-process", "object_ids": [], "event_ids": [],
             "object_types": [], "event_types": [], "match": "any",
             "include_history": False, "context": False, **(query or {})}
    if query["preset"] not in (*PRESETS, "custom") or query["match"] not in ("any", "all"):
        raise ValueError("Unknown preset or match operator")
    classes = query.get("classes", []) if query["preset"] == "custom" else PRESETS[query["preset"]]
    if query["preset"] != "custom":
        query.pop("classes", None)
    if not classes or any(c not in CLASSES for c in classes):
        raise ValueError("Projection requires known ontology classes")
    for key in ("object_ids", "event_ids", "object_types", "event_types"):
        if not isinstance(query[key], list) or any(not isinstance(v, str) for v in query[key]):
            raise ValueError(f"{key} must be a list of strings")
    turns, matches = [], []
    for turn in compiled["turns"]:
        objects = set(turn["active_object_ids"])
        if query["include_history"]:
            objects.update(turn["history_object_ids"])
        events = set(turn["event_ids"])
        types = {compiled["objects"][oid]["type"] for oid in objects}
        event_types = {compiled["events"][eid]["type"] for eid in events}
        checks = ([oid in objects for oid in query["object_ids"]]
                  + [eid in events for eid in query["event_ids"]]
                  + [typ in types for typ in query["object_types"]]
                  + [typ in event_types for typ in query["event_types"]])
        matched = not checks or (all(checks) if query["match"] == "all" else any(checks))
        if matched:
            matches.append(turn["id"])
        if matched or query["context"]:
            projected = {**turn, "matched": matched,
                         "lane_ids": {c: [oid for oid in turn["object_ids"][c] if oid in objects] for c in classes}}
            turns.append(projected)
    # Keep original explicit relations and raw evidence with the exported view.
    # Objects outside visible lanes are supporting evidence, not projected nodes.
    return {"version": "loopocel-sequence-projection/1", "log_id": compiled["id"],
            "source": compiled["source"], "query": query, "matched_turn_ids": matches,
            "selected_turn_ids": [t["id"] for t in turns], "turns": turns,
            "objects": compiled["objects"], "events": compiled["events"],
            "warnings": compiled["warnings"]}
