"""Treatment audit for R06: is the inference-setting intervention in the log?

First, ``prompt_temperatures`` reads the sampling temperature of
every Turn out of the constructed OCEL alone -- the Prompt object's captured
request parameters -- and touches no schedule, condition sidecar, protocol.json or
raw request file. Only afterwards does ``audit`` join those values to the frozen
schedule and count the matches.

Second, ``determinism`` compares each greedy re-run with its
original slot on the exact captured request bytes and on the OCEL Response
content, and reports the first Turn at which they diverge.

This module imports no R06 runner code and no analysis code on purpose: it must
be able to contradict both.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _payload(obj):
    attributes = [a for a in obj.get("attributes", []) if a["name"] == "payload"]
    require(bool(attributes), f"Object without payload: {obj['id']}")
    return json.loads(max(attributes, key=lambda a: a["time"])["value"])


def _linked(obj, qualifier):
    return [r["objectId"] for r in obj.get("relationships", []) if r["qualifier"] == qualifier]


def prompt_temperatures(log):
    """Per-Turn inference settings, read from the OCEL graph and nothing else."""
    objects = {obj["id"]: obj for obj in log["objects"]}
    require(len(objects) == len(log["objects"]), "Duplicate OCEL object id")
    rows = []
    for oid, obj in objects.items():
        if obj["type"] != "Turn":
            continue
        prompts = _linked(obj, "hasPrompt")
        require(len(prompts) == 1, f"Turn without exactly one Prompt: {oid}")
        prompt = objects[prompts[0]]
        require(prompt["type"] == "Prompt", f"hasPrompt does not name a Prompt: {oid}")
        parameters = _payload(prompt).get("parameters")
        require(isinstance(parameters, dict), f"Prompt without captured request parameters: {prompts[0]}")
        require("temperature" in parameters, f"Prompt without a captured temperature: {prompts[0]}")
        index = _payload(obj).get("index")
        require(isinstance(index, int), f"Turn without an index: {oid}")
        rows.append({"turn_id": oid, "index": index, "prompt_id": prompts[0],
                     "temperature": parameters["temperature"], "seed": parameters.get("seed"),
                     "model": parameters.get("model"), "top_p": parameters.get("top_p"),
                     "top_k": parameters.get("top_k")})
    rows.sort(key=lambda row: row["index"])
    require(len({row["index"] for row in rows}) == len(rows), "Duplicate Turn index")
    return rows


def responses(log):
    """Per-Turn Response evidence, keyed by Turn index, from the OCEL graph only."""
    objects = {obj["id"]: obj for obj in log["objects"]}
    rows = {}
    for oid, obj in objects.items():
        if obj["type"] != "Turn":
            continue
        index = _payload(obj)["index"]
        linked = _linked(obj, "hasResponse")
        if not linked:
            rows[index] = {"response_id": None, "message": None, "message_sha256": None,
                           "finish_reason": None, "usage": None}
            continue
        payload = _payload(objects[linked[0]])
        provider = payload.get("provider") or {}
        choices = provider.get("choices") or [{}]
        rows[index] = {"response_id": linked[0], "message": payload.get("message"),
                       "message_sha256": digest(payload.get("message")),
                       "finish_reason": choices[0].get("finish_reason"),
                       "usage": provider.get("usage")}
    return rows


def audit(root):
    """Join OCEL-read temperatures to the frozen schedule and count agreement."""
    root = Path(root).resolve()
    plan = read(root / "study-protocol.json")
    slots, turns_audited, turns_matching = [], 0, 0
    for row in plan["trajectories"]:
        log_path = root / row["directory"] / "loopocel.json"
        if not log_path.exists():
            slots.append({"directory": row["directory"], "outcome": "no_ocel",
                          "scheduled_temperature": row["temperature"], "turns": 0,
                          "matching_turns": 0})
            continue
        observed = prompt_temperatures(read(log_path))
        scheduled = row["temperature"]
        matching = [item for item in observed if item["temperature"] == scheduled]
        mismatched = [{"index": item["index"], "prompt_id": item["prompt_id"],
                       "observed_temperature": item["temperature"]}
                      for item in observed if item["temperature"] != scheduled]
        seed_mismatch = [{"index": item["index"], "observed_seed": item["seed"],
                          "expected_seed": row["seed"] + item["index"]}
                         for item in observed if item["seed"] != row["seed"] + item["index"]]
        model_mismatch = sorted({item["model"] for item in observed} - {row["model"]})
        turns_audited += len(observed)
        turns_matching += len(matching)
        slots.append({"directory": row["directory"], "provider": row["provider"],
                      "history": row["condition"]["history"], "case_id": row["case_id"],
                      "replicate": row["replicate"], "run_kind": row["run_kind"],
                      "scheduled_temperature": scheduled, "turns": len(observed),
                      "matching_turns": len(matching),
                      "observed_temperatures": sorted({item["temperature"] for item in observed}),
                      "outcome": "match" if not mismatched else "mismatch",
                      "mismatched_turns": mismatched, "seed_mismatches": seed_mismatch,
                      "model_mismatches": model_mismatch})
    mismatch_slots = [slot for slot in slots if slot["outcome"] == "mismatch"]
    other = [slot for slot in slots if slot.get("seed_mismatches") or slot.get("model_mismatches")]
    return {"study_protocol_sha256": hashlib.sha256((root / "study-protocol.json").read_bytes()).hexdigest(),
            "method": "Temperature per Turn read from the OCEL Prompt payload; the schedule was "
                      "consulted only to compare, never to supply a value.",
            "turns_audited": turns_audited, "turns_matching_schedule": turns_matching,
            "turns_disagreeing": turns_audited - turns_matching,
            "slots_audited": len(slots), "slots_without_ocel": sum(s["outcome"] == "no_ocel" for s in slots),
            "slots_with_temperature_mismatch": [slot["directory"] for slot in mismatch_slots],
            "slots_with_seed_or_model_mismatch": [slot["directory"] for slot in other],
            "temperature_histogram": {str(key): value for key, value in sorted(Counter(
                temperature for slot in slots for temperature in slot.get("observed_temperatures", [])).items())},
            "passed": turns_audited > 0 and not mismatch_slots and not other,
            "slots": slots}


def _first_difference(left, right):
    if left == right:
        return None
    if not isinstance(left, str) or not isinstance(right, str):
        return {"kind": "non_string_payload"}
    for offset, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return {"kind": "string", "offset": offset, "left_excerpt": left[offset:offset + 120],
                    "right_excerpt": right[offset:offset + 120]}
    return {"kind": "length", "left_length": len(left), "right_length": len(right)}


def _request_chain(directory):
    directory = Path(directory) / "provider"
    if not directory.is_dir():
        return []
    return [{"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "body": json.loads(path.read_bytes())}
            for path in sorted(directory.glob("turn-*-request.raw"))]


def _compare_requests(left, right):
    differences = []
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        if a is None or b is None:
            differences.append({"turn": index + 1, "reason": "request missing on one side",
                                "left_present": a is not None, "right_present": b is not None})
            continue
        if a["sha256"] == b["sha256"]:
            continue
        fields = sorted({key for key in set(a["body"]) | set(b["body"])
                         if a["body"].get(key) != b["body"].get(key)})
        differences.append({"turn": index + 1, "reason": "request bytes differ",
                            "differing_fields": fields,
                            "left_sha256": a["sha256"], "right_sha256": b["sha256"]})
    return differences


def determinism(root):
    """Compare every greedy re-run with its original slot."""
    root = Path(root).resolve()
    plan = read(root / "study-protocol.json")
    primary = {(row["provider"], row["condition"]["history"], row["case_id"], row["temperature"],
                row["replicate"]): row for row in plan["trajectories"] if row["run_kind"] == "primary"}
    pairs = []
    for row in plan["trajectories"]:
        if row["run_kind"] != "determinism_rerun":
            continue
        key = (row["provider"], row["condition"]["history"], row["case_id"], row["temperature"],
               row["replicate"])
        require(key in primary, f"Determinism re-run without an original slot: {row['directory']}")
        original, repeat = primary[key], row
        paths = [root / original["directory"], root / repeat["directory"]]
        entry = {"provider": row["provider"], "history": row["condition"]["history"],
                 "case_id": row["case_id"], "temperature": row["temperature"], "seed": row["seed"],
                 "original": original["directory"], "repeat": repeat["directory"]}
        if not all((path / "loopocel.json").exists() for path in paths):
            entry.update(outcome="incomplete_pair",
                         present=[(path / "loopocel.json").exists() for path in paths])
            pairs.append(entry)
            continue
        chains = [_request_chain(path) for path in paths]
        request_differences = _compare_requests(*chains)
        left, right = (responses(read(path / "loopocel.json")) for path in paths)
        response_differences = []
        for index in sorted(set(left) | set(right)):
            a, b = left.get(index), right.get(index)
            if a is not None and b is not None and a["message_sha256"] == b["message_sha256"]:
                continue
            response_differences.append({
                "turn": index,
                "left_sha256": (a or {}).get("message_sha256"),
                "right_sha256": (b or {}).get("message_sha256"),
                "left_finish_reason": (a or {}).get("finish_reason"),
                "right_finish_reason": (b or {}).get("finish_reason"),
                "left_usage": (a or {}).get("usage"), "right_usage": (b or {}).get("usage"),
                "content_difference": _first_difference(((a or {}).get("message") or {}).get("content"),
                                                        ((b or {}).get("message") or {}).get("content"))})
        entry.update(turns=[len(chains[0]), len(chains[1])],
                     responses_compared=len(set(left) | set(right)),
                     identical_request_chain=not request_differences,
                     identical_responses=not response_differences,
                     request_differences=request_differences,
                     response_differences=response_differences,
                     first_divergent_turn=min([item["turn"] for item in response_differences]
                                              + [item["turn"] for item in request_differences],
                                              default=None),
                     outcome="reproducible" if not request_differences and not response_differences
                             else "not_reproducible")
        pairs.append(entry)
    complete = [pair for pair in pairs if pair["outcome"] in ("reproducible", "not_reproducible")]
    return {"pairs_planned": sum(row["run_kind"] == "determinism_rerun" for row in plan["trajectories"]),
            "pairs_compared": len(complete),
            "reproducible_pairs": sum(pair["outcome"] == "reproducible" for pair in complete),
            "scope": "Greedy reproducibility of this serving stack for identical requests and seeds. "
                     "One world per provider x history; not a claim about other inputs or builds.",
            "passed": bool(complete) and all(pair["outcome"] == "reproducible" for pair in complete),
            "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    treatment, repeats = audit(args.root), determinism(args.root)
    for name, value in (("treatment-audit.json", treatment), ("determinism.json", repeats)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: treatment[key] for key in
                      ("turns_audited", "turns_matching_schedule", "turns_disagreeing",
                       "slots_audited", "slots_without_ocel", "passed")}
                     | {"determinism": {key: repeats[key] for key in
                                        ("pairs_planned", "pairs_compared", "reproducible_pairs", "passed")}},
                     indent=2))


if __name__ == "__main__":
    main()
