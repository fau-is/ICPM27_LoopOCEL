"""R05: within-cell replication of R03's narrow-disclosure history contrast.

A separate study (own identifier, own root). R03's harness, service, capture,
converter and verifier are imported unchanged; the R03 study root is read-only.
The only runtime parameters set here are the owned tunnel endpoints and the
transport timeout; request bodies are still built by the R01/R03 code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import experiments.freight_round1.run as r1  # noqa: E402
import experiments.freight_ablation_round3.run as r3  # noqa: E402

STUDY_ID = "freight-replication-round5/1"
R03_ROOT = "results/freight-ablation-round3"
PROTOCOL_NOTE = "data/freight-replication-round5/PROTOCOL.md"   # prose protocol note bound at freeze time; not released
PROVIDERS = ("gemma", "qwen")
HISTORIES = ("full", "headless")
DISCLOSURE = "narrow"
REPLICATES = 5
R03_SEED_BASE = 91173          # R03: seed = 91173 + index of the case in the 20-case list
REPLICATE_OFFSET = 1000        # R05: + 1000 * replicate index (1..5)
SCHEDULE_SEED = 19092026
MAX_TURNS = 12
MAX_TRAJECTORIES = 100
BUDGET_SECONDS = 120 * 60
HTTP_TIMEOUT_SECONDS = 180     # R03 used 75 s; a shared model server may queue requests
WORKER_TIMEOUT_SECONDS = 2400  # R03's per-slot subprocess ceiling, unchanged
ENDPOINTS = {"gemma": "http://127.0.0.1:18583", "qwen": "http://127.0.0.1:18584"}
EXECUTION_CODE = (
    "experiments/freight_replication_round5/run.py",
    "experiments/freight_ablation_round3/run.py",
    "experiments/freight_ablation_round3/scenario.py",
    "experiments/freight_ablation_round3/verify.py",
    "experiments/freight_round1/run.py",
    "experiments/freight_round1/convert.py",
    "experiments/freight_round1/verify.py",
    "experiments/freight_round1/ocel20-schema-json.json",
)
ANALYSIS_CODE = (
    "experiments/freight_replication_round5/analyze.py",
    "experiments/freight_ablation_round3/analyze.py",
    "experiments/freight_ablation_round3/summarize_process.py",
)
TEST_CODE = ("experiments/freight_replication_round5/tests_replication.py",)
HASHED_FILES = ("protocol.json", "run-result.json", "decision-index.json", "loopocel.json",
                "capture.jsonl", "harness-oracle.json", "service.jsonl", "verification.json",
                "provider-models.json", "provider-props.json")
INFRASTRUCTURE_FAILURES = ("provider_error", "worker_error", "failed")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(r3.canonical(value).encode()).hexdigest()


def select_worlds(cases):
    """First case id of each archetype in authored order, plus the last case id overall."""
    chosen, seen = [], set()
    for case in cases:
        if case["archetype"] not in seen:
            seen.add(case["archetype"])
            chosen.append(case["id"])
    last = cases[-1]["id"]
    if last in chosen:
        raise ValueError("World rule would select the same case twice")
    return chosen + [last]


def slot_seed(case_index, replicate):
    if not 1 <= replicate <= REPLICATES:
        raise ValueError(f"Replicate index outside 1..{REPLICATES}: {replicate}")
    return R03_SEED_BASE + case_index + REPLICATE_OFFSET * replicate


def seed_separation(case_indices):
    """Turn-level seed ranges of R03 and of every R05 replicate index must be disjoint."""
    spans = {0: {R03_SEED_BASE + i + t for i in case_indices for t in range(1, MAX_TURNS + 1)}}
    for replicate in range(1, REPLICATES + 1):
        spans[replicate] = {slot_seed(i, replicate) + t for i in case_indices for t in range(1, MAX_TURNS + 1)}
    for left in spans:
        for right in spans:
            if left < right and spans[left] & spans[right]:
                raise ValueError(f"Seed ranges overlap: replicate {left} and {right}")
    return {"turn_seed_span": {str(k): [min(v), max(v)] for k, v in sorted(spans.items())},
            "r03_is_replicate_index_0": True,
            "rule": "No R05 slot seed, and no R05 Turn seed, equals any R03 seed for the same slot."}


def build_schedule(worlds, case_index):
    """Replicate index is the outer block; both histories of a world share one seed."""
    rows = []
    for replicate in range(1, REPLICATES + 1):
        for position, provider in enumerate(PROVIDERS):
            block = [{"provider": provider, "model": r3.MODELS[provider],
                      "condition": {"disclosure": DISCLOSURE, "history": history},
                      "case_id": case, "replicate": replicate,
                      "seed": slot_seed(case_index[case], replicate),
                      "r03_seed": R03_SEED_BASE + case_index[case],
                      "directory": f"trajectories/{provider}/{DISCLOSURE}-{history}/r{replicate}/{case}"}
                     for case in worlds for history in HISTORIES]
            random.Random(SCHEDULE_SEED + 100 * replicate + position).shuffle(block)
            rows.extend(block)
    if len(rows) != MAX_TRAJECTORIES or len({row["directory"] for row in rows}) != len(rows):
        raise ValueError("Schedule does not have the pre-registered size")
    for row in rows:
        if row["seed"] == row["r03_seed"]:
            raise ValueError("An R05 slot reuses its R03 seed")
    matched = {}
    for row in rows:
        key = (row["provider"], row["case_id"], row["replicate"])
        matched.setdefault(key, set()).add(row["seed"])
    if any(len(seeds) != 1 for seeds in matched.values()):
        raise ValueError("Full and headless of one replicate must share the seed")
    return rows


def prepare(root, r03_root=None, endpoints=None):
    root = Path(root).resolve()
    r03_root = Path(r03_root).resolve() if r03_root else ROOT / R03_ROOT
    if (root / "study-protocol.json").exists():
        raise ValueError("Study is already frozen")
    r03 = json.loads((r03_root / "study-protocol.json").read_text())
    cases = []
    for case_id in r03["case_ids"]:
        path = r03_root / "cases" / (case_id + ".json")
        if sha(path) != r03["case_hashes"][case_id]:
            raise ValueError(f"R03 frozen case changed: {case_id}")
        cases.append(json.loads(path.read_text()))
    worlds = select_worlds(cases)
    case_index = {case["id"]: index for index, case in enumerate(cases)}
    copied = {}
    for case in (c for c in cases if c["id"] in worlds):
        names = ["cases/" + case["id"] + ".json"] + [
            str(Path(case["source_checkpoint"]["path"]).parent / name) for name in ("loopocel.json", "capture.jsonl")]
        for name in names:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(r03_root / name, root / name)
            if sha(root / name) != sha(r03_root / name):
                raise ValueError(f"Copy differs from R03 source: {name}")
            copied[name] = sha(root / name)
        if copied[case["source_checkpoint"]["path"]] != case["source_checkpoint"]["sha256"]:
            raise ValueError(f"R03 frozen checkpoint changed: {case['id']}")
    protocol = {
        "version": STUDY_ID, "frozen_at": r3.now(),
        "separate_study": "R05 is a new study with its own identifier and root. It is not a resumption of R03; "
                          "R03 files and hash guards are read-only and untouched.",
        "providers": list(PROVIDERS), "models": {p: r3.MODELS[p] for p in PROVIDERS},
        "disclosure": DISCLOSURE, "skill": "none", "histories": list(HISTORIES),
        "world_rule": select_worlds.__doc__, "case_ids": worlds,
        "case_archetypes": {c["id"]: c["archetype"] for c in cases if c["id"] in worlds},
        "replicates": REPLICATES, "planned_trajectories": MAX_TRAJECTORIES,
        "seed_rule": {"r03": "seed = 91173 + case index in R03's 20-case list; Turn t is sampled with seed + t",
                      "r05": "seed = 91173 + case index + 1000 * replicate, replicate in 1..5; Turn t uses seed + t",
                      "matched": "full and headless of one world, replicate and provider share the seed, as in R03",
                      "r03_seed_base": R03_SEED_BASE, "replicate_offset": REPLICATE_OFFSET},
        "seed_separation": seed_separation(sorted(case_index[c] for c in worlds)),
        "schedule_seed": SCHEDULE_SEED, "trajectories": build_schedule(worlds, case_index),
        "max_turns": MAX_TURNS, "sampling": r3.SAMPLING,
        "landmarks": ["after_first_listing", "after_first_inspection", "first_booking"],
        "budget": {"max_trajectories": MAX_TRAJECTORIES, "max_generation_seconds": BUDGET_SECONDS,
                   "rule": "A replicate index starts only if elapsed + longest completed replicate index <= budget. "
                           "No trajectory starts after the budget. Only complete replicate indices are analysed."},
        "endpoints": dict(endpoints or ENDPOINTS), "http_timeout_seconds": HTTP_TIMEOUT_SECONDS,
        "worker_timeout_seconds": WORKER_TIMEOUT_SECONDS,
        "freeze_rule": "An attempted slot is never deleted or rerun. Failed, capped and invalid attempts stay in the denominators.",
        "r03_reference": {"root": R03_ROOT, "study_protocol_sha256": sha(r03_root / "study-protocol.json"),
                          "use": "Reported alongside as reference, never pooled with R05 replicates."},
        "source_hashes": {name: sha(ROOT / name) for name in EXECUTION_CODE},
        "analysis_code_hashes": {name: sha(ROOT / name) for name in ANALYSIS_CODE},
        "case_hashes": {case: copied["cases/" + case + ".json"] for case in worlds},
        "copied_file_hashes": copied,
    }
    r3.write(root / "study-protocol.json", protocol)
    return protocol


def freeze(root, note=PROTOCOL_NOTE):
    """Bind the prose protocol, the machine protocol and every code file before generation."""
    root = Path(root).resolve()
    path = root / "execution" / "freeze-receipt.json"
    if path.exists():
        raise ValueError("Freeze receipt already exists; receipts are never rewritten")
    study = json.loads((root / "study-protocol.json").read_text())
    for group in ("source_hashes", "analysis_code_hashes"):
        for name, expected in study[group].items():
            if sha(ROOT / name) != expected:
                raise ValueError(f"Frozen {group} entry changed before the first generation call: {name}")
    if any((root / row["directory"]).exists() for row in study["trajectories"]):
        raise ValueError("A trajectory directory exists before the freeze receipt")
    receipt = {"frozen_at": r3.now(), "study_id": study["version"], "generation_calls_before_freeze": 0,
               "rule": "No generation call precedes this receipt; the protocol note and all code are bound here.",
               "study_protocol_sha256": sha(root / "study-protocol.json"),
               "protocol_note": note, "protocol_note_sha256": sha(ROOT / note),
               "execution_code_sha256": {name: sha(ROOT / name) for name in EXECUTION_CODE},
               "analysis_code_sha256": {name: sha(ROOT / name) for name in ANALYSIS_CODE},
               "test_code_sha256": {name: sha(ROOT / name) for name in TEST_CODE}}
    if (root / "offline-tests.txt").exists():
        receipt["offline_test_log_sha256"] = sha(root / "offline-tests.txt")
    r3.write(path, receipt)
    return receipt


class _PatientOpener:
    """Same opener as R01's http(); only the timeout argument is replaced."""

    def __init__(self, inner, timeout):
        self._inner, self._timeout = inner, timeout

    def open(self, request, timeout=None):
        return self._inner.open(request, timeout=self._timeout)


def install_transport(endpoints, timeout):
    original = r1.build_opener
    r1.build_opener = lambda *handlers: _PatientOpener(original(*handlers), timeout)
    r3.ENDPOINTS = dict(endpoints)


def worker(root, index):
    root = Path(root).resolve()
    study = json.loads((root / "study-protocol.json").read_text())
    row = study["trajectories"][index]
    install_transport(study["endpoints"], study["http_timeout_seconds"])
    return r3.run(root, root / row["directory"], row["provider"], row["case_id"], row["condition"],
                  row["seed"], cohort="formal", max_turns=study["max_turns"])


def identity_check(provider, endpoint):
    """/health must be ok and /v1/models must list exactly the expected model id. No fallback."""
    record = {"checked_at": r3.now(), "provider": provider, "endpoint": endpoint, "expected": r3.MODELS[provider]}
    try:
        record["health"] = r1.http(endpoint, "/health")[0]
        record["model_ids"] = [row["id"] for row in r1.http(endpoint, "/v1/models")[0]["data"]]
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["passed"] = (record.get("health") == {"status": "ok"}
                        and record.get("model_ids") == [r3.MODELS[provider]])
    return record


def _append(path, lock, value):
    with lock, Path(path).open("a") as stream:
        stream.write(r3.canonical(value) + "\n")


def attempt(root, study, index, verify):
    """One slot in a fresh process, then R03 verification. Returns the receipt."""
    row = study["trajectories"][index]
    directory = root / row["directory"]
    if directory.exists():
        raise RuntimeError(f"Slot already attempted; never rerun: {row['directory']}")
    log = root / "logs" / (row["directory"].removeprefix("trajectories/").replace("/", "-") + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "worker", str(root), "--index", str(index)]
    started = r3.now()
    with log.open("w") as stream:
        try:
            exit_code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                       timeout=study["worker_timeout_seconds"]).returncode
        except subprocess.TimeoutExpired:
            exit_code = "worker_timeout"
    result_path = directory / "run-result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {"status": "worker_error"}
    receipt = {**row, "index": index, "started_at": started, "exit_code": exit_code,
               "status": result["status"], "turns": result.get("turns"),
               "business_success": result.get("business_success"), "error": result.get("error")}
    if (directory / "loopocel.json").exists():
        try:
            receipt["verification_passed"] = bool(verify(directory)["passed"])
        except Exception as exc:
            receipt.update(verification_passed=False, verification_error=f"{type(exc).__name__}: {exc}")
    else:
        receipt.update(verification_passed=False, verification_error="no OCEL to verify")
    provider_dir = directory / "provider"
    receipt["generation_requests"] = len(list(provider_dir.glob("turn-*-request.raw")))
    receipt["generation_responses"] = len(list(provider_dir.glob("turn-*-response.raw")))
    receipt["files"] = {name: sha(directory / name) for name in HASHED_FILES if (directory / name).exists()}
    if (directory / "protocol.json").exists():
        scenario = json.loads((directory / "protocol.json").read_text())["scenario"]
        receipt["role_map_sha256"] = digest(scenario["role_by_object"])
    receipt["finished_at"] = r3.now()
    return receipt


def execute(root, providers=PROVIDERS):
    from experiments.freight_ablation_round3.verify import verify
    root = Path(root).resolve()
    plan_path = root / "study-protocol.json"
    plan_hash, study = sha(plan_path), json.loads(plan_path.read_text())
    execution = root / "execution"
    execution.mkdir(exist_ok=True)
    if not (execution / "freeze-receipt.json").exists():
        raise RuntimeError("Freeze receipt must exist before the first generation call")
    receipts_path, lock = execution / "receipts.jsonl", threading.Lock()
    done = {json.loads(line)["index"] for line in receipts_path.read_text().splitlines()} if receipts_path.exists() else set()
    clock_path = execution / "clock.json"
    if not clock_path.exists():
        r3.write(clock_path, {"first_started_at": r3.now(), "first_started_epoch": time.time()})
    origin = json.loads(clock_path.read_text())["first_started_epoch"]
    elapsed = lambda: time.time() - origin
    durations, stop_reason, arm_errors = [], "all planned replicate indices attempted", {}

    def block(provider, replicate):
        check = identity_check(provider, study["endpoints"][provider])
        _append(execution / "identity-checks.jsonl", lock, {**check, "replicate": replicate})
        if not check["passed"]:
            raise RuntimeError(f"Provider identity check failed; arm stopped, no fallback: {provider}")
        failures = 0
        for index, row in enumerate(study["trajectories"]):
            if row["provider"] != provider or row["replicate"] != replicate or index in done:
                continue
            if sha(plan_path) != plan_hash:
                raise RuntimeError("Frozen schedule changed")
            if elapsed() >= study["budget"]["max_generation_seconds"]:
                raise RuntimeError("Generation budget exhausted inside a replicate index")
            receipt = attempt(root, study, index, verify)
            _append(receipts_path, lock, receipt)
            print(r3.canonical({k: receipt.get(k) for k in ("directory", "status", "turns", "business_success",
                                                           "verification_passed")}), flush=True)
            failures = failures + 1 if receipt["status"] in INFRASTRUCTURE_FAILURES else 0
            if failures >= 2:
                raise RuntimeError(f"Two consecutive infrastructure failures; arm paused, attempts retained: {provider}")

    def guarded(provider, replicate):
        try:
            block(provider, replicate)
        except Exception as exc:
            arm_errors[provider] = f"{type(exc).__name__}: {exc}"

    for replicate in range(1, study["replicates"] + 1):
        if durations and elapsed() + max(durations) > study["budget"]["max_generation_seconds"]:
            stop_reason = f"budget rule: replicate index {replicate} not started"
            break
        began = time.time()
        threads = [threading.Thread(target=guarded, args=(provider, replicate)) for provider in providers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        durations.append(time.time() - began)
        _append(execution / "replicate-log.jsonl", lock, {"replicate": replicate, "finished_at": r3.now(),
                "seconds": durations[-1], "elapsed_seconds": elapsed(), "arm_errors": dict(arm_errors)})
        if arm_errors:
            stop_reason = f"arm stopped in replicate index {replicate}: {arm_errors}"
            break
    summary = {"finished_at": r3.now(), "stop_reason": stop_reason, "providers": list(providers),
               "elapsed_seconds_since_first_start": elapsed(), "study_protocol_sha256": plan_hash}
    _append(execution / "executor-log.jsonl", lock, summary)
    print(r3.canonical(summary), flush=True)
    return summary


def write_manifest(root):
    """Bind every attempted trajectory's files (protocol.json and role map included) by SHA-256."""
    root = Path(root).resolve()
    execution = root / "execution"
    study = json.loads((root / "study-protocol.json").read_text())
    receipts = [json.loads(line) for line in (execution / "receipts.jsonl").read_text().splitlines()]
    if len({r["index"] for r in receipts}) != len(receipts):
        raise ValueError("A slot has more than one receipt")
    by_replicate = {}
    for receipt in receipts:
        by_replicate.setdefault(receipt["replicate"], []).append(receipt)
    providers = sorted({r["provider"] for r in receipts})
    per_index = len(providers) * len(study["histories"]) * len(study["case_ids"])
    complete = sorted(k for k, rows in by_replicate.items() if len(rows) == per_index)
    lines = lambda name: ([json.loads(line) for line in (execution / name).read_text().splitlines()]
                          if (execution / name).exists() else [])
    manifest = {
        "study_id": study["version"], "recorded_at": r3.now(),
        "study_protocol_sha256": sha(root / "study-protocol.json"),
        "freeze_receipt_sha256": sha(execution / "freeze-receipt.json"),
        "freeze_receipt": json.loads((execution / "freeze-receipt.json").read_text()),
        "clock": json.loads((execution / "clock.json").read_text()),
        "providers_attempted": providers, "slots_per_replicate_index": per_index,
        "complete_replicate_indices": complete,
        "incomplete_replicate_indices": sorted(set(by_replicate) - set(complete)),
        "attempted_trajectories": len(receipts),
        "generation_requests": sum(r["generation_requests"] for r in receipts),
        "generation_responses": sum(r["generation_responses"] for r in receipts),
        "verification_passed": sum(bool(r["verification_passed"]) for r in receipts),
        "first_attempt_started_at": min(r["started_at"] for r in receipts),
        "last_attempt_finished_at": max(r["finished_at"] for r in receipts),
        "replicate_log": lines("replicate-log.jsonl"), "executor_log": lines("executor-log.jsonl"),
        "identity_checks": lines("identity-checks.jsonl"),
        "code_sha256_at_manifest": {name: sha(ROOT / name) for name in EXECUTION_CODE + ANALYSIS_CODE},
        "trajectories": sorted(receipts, key=lambda r: r["index"]),
    }
    r3.write(root / "execution-manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "freeze", "worker", "execute", "manifest"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=list(PROVIDERS))
    args = parser.parse_args()
    if args.mode == "prepare":
        value = prepare(args.root)
        print(r3.canonical({"case_ids": value["case_ids"], "planned_trajectories": len(value["trajectories"]),
                            "frozen_at": value["frozen_at"]}))
    elif args.mode == "freeze":
        print(r3.canonical(freeze(args.root)))
    elif args.mode == "worker":
        print(r3.canonical(worker(args.root, args.index)))
    elif args.mode == "execute":
        execute(args.root, tuple(args.providers))
    else:
        value = write_manifest(args.root)
        print(r3.canonical({k: value[k] for k in ("attempted_trajectories", "generation_requests",
                                                  "verification_passed", "complete_replicate_indices")}))
