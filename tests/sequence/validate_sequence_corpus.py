#!/usr/bin/env python3
"""Read-only, bounded corpus checks; no provider calls and no browser required.

Run from the repository root with PYTHONPATH=src:
  python tests/validate_sequence_corpus.py --dataset DATASET.json \
    --expected-prompts HASHES.json --receipt /tmp/sequence-corpus-validation.json

The prompt oracle hashes json.dumps(request['messages'], sort_keys=True,
ensure_ascii=False, separators=(',', ':')). Regenerate it independently from
saved provider requests with repeated --study-root ROOT instead of (or together
with) --expected-prompts. Missing extracted requests are read from the existing
ROOT/archives/PROVIDER-trajectories.tar.gz after archive/member hash checks.
--write-expected FILE optionally saves the regenerated hashes (never messages).
The corpus contains 240 logs / 2047 prompts by default; explicit count options
allow applying the same bounded checks to another saved corpus.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

from loopocel.sequence.model import CLASSES, project_view


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_oracle(logs, roots):
    """Use protocol paths and captured Turn indices, never reconstructed messages."""
    expected, evidence = {}, {}
    by_study = {Path(root).resolve().name: Path(root).resolve() for root in roots}
    pending = {}
    for log in logs:
        study = log["metadata"]["study"]
        root = by_study[study]
        if study not in pending:
            protocol = json.loads((root / "study-protocol.json").read_text())
            entries = {study + "/" + entry["directory"].removeprefix("trajectories/"): entry
                       for entry in protocol["trajectories"]}
            pending[study] = {"entries": entries, "missing": {}}
            evidence[str(root / "study-protocol.json")] = file_sha(root / "study-protocol.json")
        entry = pending[study]["entries"][log["id"]]
        for turn in log["turns"]:
            index = turn["index"]
            if not isinstance(index, int) or index < 1:
                raise ValueError(f"Unsupported captured Turn index: {log['id']} {index}")
            name = f"{entry['directory']}/provider/turn-{index:02d}-request.json"
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Request path escapes study root: {name}")
            key = log["id"] + "::" + turn["id"]
            if path.exists():
                raw = path.read_bytes()
                expected[key] = sha(canonical(json.loads(raw)["messages"]))
                evidence[str(path)] = sha(raw)
            else:
                pending[study]["missing"].setdefault(entry["provider"], {})[name] = key
    for study, state in pending.items():
        root = by_study[study]
        for provider, missing in state["missing"].items():
            archive_path = root / "archives" / f"{provider}-trajectories.tar.gz"
            manifest_path = archive_path.with_suffix(".gz.manifest.json")
            manifest = json.loads(manifest_path.read_text())
            archive_hash = file_sha(archive_path)
            if archive_hash != manifest["archive_sha256"]:
                raise ValueError(f"Archive hash mismatch: {archive_path}")
            evidence[str(archive_path)] = archive_hash
            evidence[str(manifest_path)] = file_sha(manifest_path)
            found = set()
            with tarfile.open(archive_path, "r|gz") as archive:
                for member in archive:
                    if member.isfile() and member.name in missing:
                        raw = archive.extractfile(member).read()
                        if sha(raw) != manifest["files"][member.name]["sha256"]:
                            raise ValueError(f"Archive member hash mismatch: {member.name}")
                        if member.name in found:
                            raise ValueError(f"Duplicate archive request: {member.name}")
                        found.add(member.name)
                        expected[missing[member.name]] = sha(canonical(json.loads(raw)["messages"]))
                        evidence[str(archive_path) + "::" + member.name] = sha(raw)
            if found != set(missing):
                raise ValueError(f"Missing {len(set(missing)-found)} raw requests in {archive_path}")
    return expected, {"source_count": len(evidence), "source_hash_map_sha256": sha(canonical(evidence)),
                      "study_roots": [str(root) for root in by_study.values()]}


def query_cases(log):
    """A bounded deterministic set, covering actual IDs as well as absent pins."""
    base = {"object_ids": [], "event_ids": [], "object_types": [], "event_types": [],
            "match": "any", "include_history": False, "context": False}
    configurations = [(preset, {}) for preset in
                      ("response", "prompt-response", "prompt-response-process")]
    configurations += [(preset, {"classes": ["Execution"]}) for preset in
                       ("response", "prompt-response", "prompt-response-process")]
    configurations += [("custom", {"classes": list(CLASSES)}),
                       ("custom", {"classes": ["History", "ActionResult", "ProcessObject"]})]
    for index, (preset, extra) in enumerate(configurations):
        for history in (False, True):
            for context in (False, True):
                yield f"lanes:{index}:{history}:{context}", dict(
                    base, preset=preset, include_history=history, context=context, **extra)

    first, middle, last = log["turns"][0], log["turns"][len(log["turns"]) // 2], log["turns"][-1]
    response = first["object_ids"]["Response"][0]
    last_response = last["object_ids"]["Response"][0]
    po = next(oid for oid, obj in log["objects"].items() if obj["type"] == "ProcessObject")
    event = first["event_ids"][0]
    event_type = log["events"][event]["type"]
    selections = [
        {"object_ids": [response]}, {"object_ids": [po]},
        {"object_ids": [response, last_response]},
        {"event_ids": [event]}, {"event_types": [event_type]},
        {"object_types": ["History"]}, {"object_types": ["ActionRequest", "ProcessObject"]},
        {"object_ids": [middle["id"]], "event_ids": [event]},
        {"object_ids": ["__absent_object__"], "event_ids": ["__absent_event__"]},
        {"object_ids": [response], "object_types": ["History"],
         "event_ids": [event], "event_types": ["__absent_type__"]},
    ]
    history_only = next((oid for turn in log["turns"] for oid in turn["history_object_ids"]
                         if oid not in turn["active_object_ids"]), None)
    if history_only:
        selections.append({"object_ids": [history_only]})
    current_result = next((oid for turn in log["turns"] for oid in turn["prompt"]["current_result_ids"]), None)
    if current_result:
        selections.append({"object_ids": [current_result]})
    if log["unassigned_event_ids"]:
        selections.append({"event_ids": [log["unassigned_event_ids"][0]]})
    for index, pins in enumerate(selections):
        for match in ("any", "all"):
            for history in (False, True):
                for context in (False, True):
                    yield f"pins:{index}:{match}:{history}:{context}", dict(
                        base, preset="prompt-response-process", match=match,
                        include_history=history, context=context, **pins)


def compact(result):
    return {**{key: result[key] for key in ("version", "log_id", "source", "query",
                                          "matched_turn_ids", "selected_turn_ids")},
            "turns": [{key: turn[key] for key in ("id", "matched", "lane_ids")}
                      for turn in result["turns"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--expected-prompts", type=Path)
    parser.add_argument("--study-root", type=Path, action="append", default=[])
    parser.add_argument("--write-expected", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--expected-logs", type=int, default=240)
    parser.add_argument("--expected-prompt-count", type=int, default=2047)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    started = time.monotonic()
    repo = Path(__file__).resolve().parents[2]
    dataset = json.loads(args.dataset.read_text())
    logs = dataset["logs"]
    if len(logs) != args.expected_logs or len({log["id"] for log in logs}) != len(logs):
        raise ValueError("Corpus log count/identity mismatch")
    if sum(len(log["turns"]) for log in logs) != args.expected_prompt_count:
        raise ValueError("Corpus Prompt count mismatch")
    expected = json.loads(args.expected_prompts.read_text()) if args.expected_prompts else None
    evidence = {"mode": "precomputed-canonical-raw-request-hashes"}
    if args.study_root:
        regenerated, evidence = raw_oracle(logs, args.study_root)
        evidence["mode"] = "saved-raw-provider-requests"
        if expected is not None and regenerated != expected:
            raise ValueError("Regenerated raw-request oracle differs from supplied oracle")
        expected = regenerated
    if expected is None:
        parser.error("Provide --expected-prompts or --study-root")
    if args.write_expected:
        args.write_expected.write_text(json.dumps(expected, sort_keys=True) + "\n")
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix="sequence-corpus-") as temporary:
        plan = Path(temporary) / "queries.jsonl"
        oracle = Path(temporary) / "prompt-hashes.json"
        oracle.write_text(json.dumps(expected))
        with plan.open("w") as stream:
            for log in logs:
                original = {turn["id"]: turn for turn in log["turns"]}
                for label, query in query_cases(log):
                    result = project_view(log, query)
                    assert result["objects"] == log["objects"] and result["events"] == log["events"]
                    for turn in result["turns"]:
                        assert {k: v for k, v in turn.items() if k not in ("matched", "lane_ids")} == original[turn["id"]]
                    counts[query["preset"]] += 1
                    stream.write(json.dumps({"log_id": log["id"], "label": label,
                                             "query": query, "expected": compact(result)}) + "\n")
        command = [args.node, str(repo / "tests/validate_sequence_corpus_node.js"),
                   str(args.dataset.resolve()), str(plan), str(oracle),
                   str(repo / "src/loopocel/sequence/viewer.js")]
        execution = subprocess.run(command, capture_output=True, text=True, timeout=180, check=True)
        result = json.loads(execution.stdout)
    source_paths = [Path(__file__), repo / "tests/validate_sequence_corpus_node.js",
                    repo / "src/loopocel/sequence/model.py", repo / "src/loopocel/sequence/viewer.js", args.dataset]
    if args.expected_prompts:
        source_paths.append(args.expected_prompts)
    receipt = {"status": "pass" if not result["mismatch_count"] else "fail",
               "validated_at": datetime.now(timezone.utc).isoformat(),
               "elapsed_seconds": round(time.monotonic()-started, 3),
               "python": sys.version.split()[0], "node": result.pop("node"),
               "query_counts_by_preset": dict(counts), "prompt_oracle": evidence,
               "prompt_hash_map_sha256": sha(canonical(expected)),
               "source_sha256": {str(path.resolve()): file_sha(path) for path in source_paths},
               "reproduction_argv": [sys.executable, *sys.argv],
               "comparison_scope": "Equal query, matched/selected Turn IDs, lane IDs, source/version; both exporters retain every original Turn field and the entire source object/event graph. Python warnings and JS metadata/notes are separate wrapper fields. Queries contain all shared defaults explicitly.",
               **result}
    args.receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: receipt[key] for key in ("status", "logs", "projection_checks", "prompt_checks", "mismatch_count", "elapsed_seconds")}))
    return 0 if receipt["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
