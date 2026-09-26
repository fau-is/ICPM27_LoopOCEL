"""Round 6: a sampling-temperature ablation over R03's narrow/no-skill cells.

R03's frozen worker performs every trajectory. This module only

1. selects the five R05 worlds out of R03's authored twenty and freezes its own
   schedule, checkpoints and case specs under an R06 study root,
2. rebinds R03's module-level ``SAMPLING`` and ``ENDPOINTS`` inside the single
   worker process that runs one slot, so that the temperature and the R06-owned
   tunnels reach the request without editing either checkout, and
3. checks after every slot that the scheduled temperature is actually present in
   the captured request evidence.

Behavioural diff against R03's runner: the requested ``temperature`` differs, the
endpoints are R06-owned tunnels, and one extra slot kind (``determinism_rerun``)
repeats an identical greedy request. Everything else -- prompts, disclosure,
history rule, response format, per-Turn seed derivation, 12-Turn ceiling,
context preflight, capture, conversion -- is R03's code, unmodified.

Nothing under R03's, R01's or R05's roots is written.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import loopocel.freight_ablation_round3.run as r3
from loopocel.freight_ablation_round3.scenario import build_scenarios, task_text, tool_schema
from loopocel.freight_ablation_round3.verify import verify

STUDY_VERSION = "freight-temperature-inference/1"
DISCLOSURE = "narrow"
HISTORIES = ("full", "headless")
WORLDS = 5
MAX_TURNS = 12
TEMPERATURES = (0.0, 0.3, 1.0)
REPLICATES = {0.0: 1, 0.3: 3, 1.0: 3}
REFERENCE_TEMPERATURE = 0.7
PLANNED_TRAJECTORIES = 144

# Seeds live in a band far above every R03 seed (91173 + case index) and every
# R05 seed (91173 + case index + 1000 * replicate). Turn t of a trajectory is
# sampled with seed + t, exactly as in R03, so the whole band must stay clear.
SEED_BASE = 610000
TEMPERATURE_STRIDE = 10000
REPLICATE_STRIDE = 1000
TEMPERATURE_INDEX = {0.0: 0, 0.3: 1, 1.0: 2}
SCHEDULE_SEED = 2026091906

ENDPOINTS = {"gemma": "http://127.0.0.1:18683", "qwen": "http://127.0.0.1:18684"}
BUDGET_SECONDS = 120 * 60
WORKER_TIMEOUT = 2400
EVIDENCE_FILES = ("protocol.json", "capture.jsonl", "service.jsonl", "harness-oracle.json",
                  "decision-index.json", "run-result.json", "loopocel.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(r3.canonical(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def append(path, lock, record):
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(r3.canonical(record) + "\n")


def temperature_tag(temperature):
    if temperature not in TEMPERATURE_INDEX:
        raise ValueError(f"Temperature outside the frozen factor: {temperature}")
    return f"t{round(temperature * 100):03d}"


def slot_seed(case_index, temperature, replicate):
    """Matched across history and provider; distinct for each temperature/replicate."""
    if temperature not in TEMPERATURE_INDEX:
        raise ValueError(f"Temperature outside the frozen factor: {temperature}")
    if not 1 <= replicate <= REPLICATES[temperature]:
        raise ValueError(f"Replicate {replicate} outside 1..{REPLICATES[temperature]} for {temperature}")
    if not 0 <= case_index < 20:
        raise ValueError(f"Case index outside R03's authored set: {case_index}")
    return (SEED_BASE + TEMPERATURE_STRIDE * TEMPERATURE_INDEX[temperature]
            + REPLICATE_STRIDE * replicate + case_index)


def turn_seeds(base, max_turns):
    """Every per-Turn seed a slot can consume under the shared seed + Turn rule."""
    return {base + turn for turn in range(1, max_turns + 1)}


def protocol_seeds(protocol):
    return {seed for row in protocol["trajectories"]
            for seed in turn_seeds(row["seed"], protocol["max_turns"])}


class BudgetExhausted(RuntimeError):
    """The wall-clock budget ran out; the remaining slots were never started."""


def block_admitted(elapsed, durations, budget_seconds):
    """A block starts only if the elapsed time plus the longest completed block
    still fits the budget. The first block always starts."""
    return not durations or elapsed + max(durations) <= budget_seconds


def execution_blocks():
    """Stop boundaries. Block 0 is temperature 0.0 with its determinism re-runs;
    block r is replicate r of temperature 1.0 and then 0.3. An early stop at a
    block boundary therefore leaves every remaining cell equally represented."""
    blocks = [{"index": 0, "label": "temperature-0-and-determinism", "arms": [[0.0, 1]]}]
    for replicate in (1, 2, 3):
        blocks.append({"index": replicate, "label": f"replicate-{replicate}",
                       "arms": [[1.0, replicate], [0.3, replicate]]})
    return blocks


def determinism_world(case_ids):
    """Pre-declared without looking at any outcome: first world in sorted order."""
    if len(case_ids) != WORLDS:
        raise ValueError(f"Expected {WORLDS} worlds, got {len(case_ids)}")
    return sorted(case_ids)[0]


def _slot(provider, model, temperature, replicate, history, case_id, case_index, block, kind):
    leaf = f"r{replicate}" + ("-rerun" if kind == "determinism_rerun" else "")
    return {"provider": provider, "model": model,
            "condition": {"disclosure": DISCLOSURE, "history": history},
            "case_id": case_id, "case_index": case_index,
            "temperature": temperature, "replicate": replicate,
            "block": block, "run_kind": kind,
            "seed": slot_seed(case_index, temperature, replicate),
            "directory": (f"trajectories/{provider}/{DISCLOSURE}-{history}/"
                          f"{temperature_tag(temperature)}/{leaf}/{case_id}")}


def build_schedule(case_ids, case_index):
    """Order is block by block; within a block, order is shuffled per provider."""
    rerun_world = determinism_world(case_ids)
    rows = []
    for block in execution_blocks():
        for position, (provider, model) in enumerate(r3.MODELS.items()):
            group = [_slot(provider, model, temperature, replicate, history, case_id,
                           case_index[case_id], block["index"], "primary")
                     for temperature, replicate in block["arms"]
                     for history in HISTORIES for case_id in case_ids]
            if block["index"] == 0:
                group += [_slot(provider, model, 0.0, 1, history, rerun_world,
                                case_index[rerun_world], 0, "determinism_rerun")
                          for history in HISTORIES]
            random.Random(SCHEDULE_SEED + 100 * block["index"] + position).shuffle(group)
            rows.extend(group)
    if len(rows) != PLANNED_TRAJECTORIES:
        raise ValueError(f"Schedule has {len(rows)} slots, pre-registered {PLANNED_TRAJECTORIES}")
    if len({row["directory"] for row in rows}) != len(rows):
        raise ValueError("Two scheduled slots share one directory")
    return rows


def prepare(root, worlds, r03_root, references):
    """Freeze the R06 study root. ``references`` maps a label to a frozen
    study-protocol.json whose seeds must not collide with R06's."""
    root, r03_root = Path(root).resolve(), Path(r03_root).resolve()
    if (root / "study-protocol.json").exists():
        raise ValueError("Study is already frozen")
    selected = list(worlds)
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate world in the requested list")
    if len(selected) != WORLDS:
        raise ValueError(f"R06 needs exactly {WORLDS} worlds, got {len(selected)}")
    cases = build_scenarios()
    by_id = {case["id"]: case for case in cases}
    case_index = {case["id"]: number for number, case in enumerate(cases)}
    unknown = [world for world in selected if world not in by_id]
    if unknown:
        raise ValueError(f"Unknown world(s) for R03's authored set: {unknown}")
    if "r03" not in references:
        raise ValueError("Freezing requires the R03 protocol as a seed reference")
    r03 = read(r03_root / "study-protocol.json")
    schedule = build_schedule(selected, case_index)
    used = {seed for row in schedule for seed in turn_seeds(row["seed"], MAX_TURNS)}
    checked = {}
    for label, path in sorted(references.items()):
        other = read(path)
        collision = sorted(used & protocol_seeds(other))
        if collision:
            raise ValueError(f"R06 seeds collide with {label}: {collision[:8]}")
        checked[label] = {"protocol": str(path), "sha256": sha(path),
                          "max_turns": other["max_turns"],
                          "seeds_compared": len(protocol_seeds(other))}
    root.mkdir(parents=True, exist_ok=True)
    for case_id in selected:
        case = by_id[case_id]
        directory = root / "checkpoints" / case_id
        directory.mkdir(parents=True, exist_ok=False)
        capture = r3.Capture(directory)
        capture.raw("business_initial", {"objects": case["initial_objects"]})
        for oid in case["initial_objects"]:
            capture.event("ProcessObject.Registered", subject=oid)
        r3.convert(directory)
        checkpoint = directory / "loopocel.json"
        spec = {key: deepcopy(value) for key, value in case.items() if key != "initial_objects"}
        spec.update(task_instruction=task_text(case), output_schema=tool_schema(case),
                    source_checkpoint={"path": str(checkpoint.relative_to(root)),
                                       "sha256": sha(checkpoint),
                                       "initial_state_sha256": r3.state_hash(case["initial_objects"])})
        reference_path = r03_root / "cases" / (case_id + ".json")
        if sha(reference_path) != r03["case_hashes"][case_id]:
            raise ValueError(f"R03's frozen case changed on disk: {case_id}")
        reference = read(reference_path)
        if ({k: v for k, v in spec.items() if k != "source_checkpoint"}
                != {k: v for k, v in reference.items() if k != "source_checkpoint"}):
            raise ValueError(f"World {case_id} differs from R03's frozen world")
        if (spec["source_checkpoint"]["initial_state_sha256"]
                != reference["source_checkpoint"]["initial_state_sha256"]):
            raise ValueError(f"Restored business state of {case_id} differs from R03's")
        r3.write(root / "cases" / (case_id + ".json"), spec)
    sources = [Path(__file__), ROOT / "src/loopocel/freight_ablation_round3/run.py",
               ROOT / "src/loopocel/freight_ablation_round3/scenario.py",
               ROOT / "src/loopocel/freight_round1/run.py",
               ROOT / "src/loopocel/freight_round1/convert.py"]
    protocol = {
        "version": STUDY_VERSION, "frozen_at": r3.now(), "extends": "freight-multiturn-context/1",
        "providers": list(r3.MODELS), "models": dict(r3.MODELS),
        "disclosure": DISCLOSURE, "histories": list(HISTORIES), "skill": "none",
        "case_ids": selected, "case_index_in_r03": {c: case_index[c] for c in selected},
        "world_source": "copied from R05's frozen study-protocol.json; identity checked "
                        "against R03's frozen case specs and restored state hashes",
        "temperatures": list(TEMPERATURES), "replicates_by_temperature": {str(k): v for k, v in REPLICATES.items()},
        "reference_temperature": REFERENCE_TEMPERATURE,
        "reference_use": "R05 replicates and R03's original trajectories of the same worlds are "
                         "reported in their own columns at temperature 0.7 and never pooled with R06 data",
        "max_turns": MAX_TURNS, "sampling_base": deepcopy(r3.SAMPLING),
        "sampling_override": "temperature only; every other requested setting is R03's",
        "greedy_note": "llama.cpp treats temperature 0 as greedy decoding, so top_p/top_k/min_p "
                       "are inert in the 0.0 cells although they remain in the recorded request",
        "determinism_check": {"world": determinism_world(selected),
                              "world_rule": determinism_world.__doc__,
                              "slots": 4, "temperature": 0.0,
                              "design": "one identical repeat request per provider x history, same seed"},
        "seed_rule": {"formula": "seed = 610000 + 10000 * temperature_index + 1000 * replicate + case index in R03's 20-case list",
                      "temperature_index": {str(k): v for k, v in TEMPERATURE_INDEX.items()},
                      "per_turn": "Turn t is sampled with seed + t, as in R03 and R05",
                      "matched": "full and headless of one world share the seed within a replicate index; "
                                 "both providers share it as in R03",
                      "seed_base": SEED_BASE, "temperature_stride": TEMPERATURE_STRIDE,
                      "replicate_stride": REPLICATE_STRIDE},
        "seed_disjointness": {"checked": sorted(checked), "references": checked,
                              "r06_seed_values_used": len(used)},
        "blocks": execution_blocks(),
        "execution_order": "block by block, shuffled within each block per provider; "
                           "both providers run concurrently, one request slot each",
        "budget": {"trajectories": PLANNED_TRAJECTORIES, "wall_clock_seconds": BUDGET_SECONDS,
                   "rule": "A block starts only if elapsed + the longest completed block duration "
                           "fits the budget. No trajectory starts once the budget is spent. "
                           "Attempted slots are never deleted or rerun."},
        "schedule_seed": SCHEDULE_SEED, "trajectories": schedule,
        "planned_trajectories": PLANNED_TRAJECTORIES,
        "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "case_hashes": {c: sha(root / "cases" / (c + ".json")) for c in selected},
        "landmarks": ["after_first_listing", "after_first_inspection", "first_booking"],
        "analysis_scope": "Descriptive only. Five authored worlds; wide bootstrap intervals over "
                          "worlds. Same-input variability across replicates and between-condition "
                          "differences are reported side by side and never subtracted.",
        "freeze_rule": "Determinism re-runs are separate recorded slots and are excluded from the "
                       "primary cell distributions. Failed, capped and invalid trajectories stay in "
                       "the record and in the denominators.",
    }
    r3.write(root / "study-protocol.json", protocol)
    return protocol


@contextmanager
def r03_overrides(temperature, endpoints):
    """Rebind R03's request settings for the duration of one slot in this process."""
    if temperature not in TEMPERATURE_INDEX:
        raise ValueError(f"Temperature outside the frozen factor: {temperature}")
    if set(endpoints) != set(r3.MODELS):
        raise ValueError(f"Endpoints must cover exactly {sorted(r3.MODELS)}")
    sampling, previous = {**r3.SAMPLING, "temperature": temperature}, (r3.SAMPLING, r3.ENDPOINTS)
    if "temperature" not in r3.SAMPLING:
        raise ValueError("R03's sampling no longer declares a temperature")
    r3.SAMPLING, r3.ENDPOINTS = sampling, dict(endpoints)
    try:
        yield sampling
    finally:
        r3.SAMPLING, r3.ENDPOINTS = previous


def captured_temperature_check(directory, temperature):
    """Read the treatment back out of the recorded request evidence."""
    directory = Path(directory)
    recorded = read(directory / "protocol.json")["sampling"].get("temperature")
    if recorded != temperature:
        raise ValueError(f"protocol.json records temperature {recorded}, scheduled {temperature}")
    bodies = sorted((directory / "provider").glob("turn-*-request.raw")) if (directory / "provider").is_dir() else []
    wrong = [{"file": path.name, "temperature": read(path).get("temperature")}
             for path in bodies if read(path).get("temperature") != temperature]
    if wrong:
        raise ValueError(f"Captured requests disagree with the scheduled temperature: {wrong}")
    return {"temperature": temperature, "protocol_temperature": recorded,
            "captured_requests_checked": len(bodies)}


def find_row(plan, directory):
    rows = [row for row in plan["trajectories"] if row["directory"] == directory]
    if len(rows) != 1:
        raise ValueError(f"Not exactly one scheduled slot for {directory}")
    return rows[0]


def run_slot(root, row, endpoints):
    """One trajectory through R03's worker, then the captured-treatment check."""
    root = Path(root).resolve()
    with r03_overrides(row["temperature"], endpoints):
        outcome = r3.run(root, root / row["directory"], row["provider"], row["case_id"],
                         row["condition"], row["seed"], cohort="formal", max_turns=MAX_TURNS,
                         endpoint=endpoints[row["provider"]])
    outcome["captured_temperature"] = captured_temperature_check(root / row["directory"], row["temperature"])
    return outcome


def evidence_entry(root, row):
    """Bind the per-trajectory protocol, its role map and the frozen world by hash.

    ``verification.json`` is deliberately absent: re-verification legitimately
    rewrites it, while these capture files must never change again.
    """
    root = Path(root).resolve()
    directory = root / row["directory"]
    protocol = read(directory / "protocol.json")
    roles = protocol["scenario"]["role_by_object"]
    case_file = f"cases/{row['case_id']}.json"
    return {"directory": row["directory"], "recorded_at": r3.now(),
            "files": {name: sha(directory / name) for name in EVIDENCE_FILES
                      if (directory / name).exists()},
            "role_map_sha256": digest(roles), "role_map": roles,
            "case_file": case_file, "case_sha256": sha(root / case_file),
            "study_protocol_sha256": protocol["study_protocol_sha256"]}


def execute(root, providers, endpoints, budget_seconds=BUDGET_SECONDS):
    root = Path(root).resolve()
    plan_path = root / "study-protocol.json"
    plan_hash = sha(plan_path)
    plan = read(plan_path)
    if "r05" not in plan["seed_disjointness"]["checked"]:
        raise RuntimeError("The freeze did not check seed disjointness against R05's frozen protocol")
    for name, expected in plan["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Frozen implementation changed: {name}")
    execution = root / "execution"
    execution.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    rows = defaultdict(list)
    for row in plan["trajectories"]:
        rows[row["block"], row["provider"]].append(row)
    started = time.monotonic()
    durations, errors, budget_stops, stop_reason = [], {}, {}, "all blocks attempted"

    def arm(block, provider):
        for row in rows[block, provider]:
            if sha(plan_path) != plan_hash:
                raise RuntimeError("Frozen schedule changed during execution")
            directory = root / row["directory"]
            if (directory / "verification.json").exists():
                if not read(directory / "verification.json")["passed"]:
                    raise RuntimeError(f"Prior failed verification needs audit: {row['directory']}")
                continue
            if directory.exists() and not (directory / "run-result.json").exists():
                raise RuntimeError(f"Incomplete prior attempt requires audit, not replacement: {row['directory']}")
            if not (directory / "run-result.json").exists():
                if time.monotonic() - started > budget_seconds:
                    raise BudgetExhausted(f"Budget spent before {row['directory']} was started")
                log = root / "logs" / (row["directory"].replace("/", "__") + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, str(Path(__file__).resolve()), "worker", str(root),
                           row["directory"], "--endpoint-gemma", endpoints["gemma"],
                           "--endpoint-qwen", endpoints["qwen"]]
                with log.open("w") as stream:
                    subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                   timeout=WORKER_TIMEOUT)
            if not (directory / "run-result.json").exists():
                raise RuntimeError(f"Worker produced no result for {row['directory']}")
            result = read(directory / "run-result.json")
            report = verify(directory)
            append(execution / "evidence-manifest.jsonl", lock, evidence_entry(root, row))
            receipt = {"finished_at": r3.now(), "endpoint": endpoints[provider],
                       **{key: row[key] for key in ("provider", "model", "condition", "case_id",
                                                    "temperature", "replicate", "block", "run_kind",
                                                    "seed", "directory")},
                       "status": result["status"], "turns": result["turns"],
                       "business_success": result["business_success"],
                       "captured_temperature": None, "verification_passed": report["passed"]}
            try:
                # Re-read the treatment from the evidence, independently of the worker.
                receipt["captured_temperature"] = captured_temperature_check(directory, row["temperature"])
            finally:
                append(execution / (provider + ".jsonl"), lock, receipt)
                print(r3.canonical(receipt), flush=True)
            if not report["passed"]:
                raise RuntimeError(f"Capture integrity failed: {row['directory']}")

    def guarded(block, provider):
        try:
            arm(block, provider)
        except BudgetExhausted as exc:
            with lock:
                budget_stops[provider] = str(exc)
        except Exception as exc:
            with lock:
                errors[provider] = f"{type(exc).__name__}: {exc}"

    for block in sorted({row["block"] for row in plan["trajectories"]}):
        if not block_admitted(time.monotonic() - started, durations, budget_seconds):
            stop_reason = f"budget rule: block {block} not started"
            break
        block_started = time.monotonic()
        threads = [threading.Thread(target=guarded, args=(block, provider)) for provider in providers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        durations.append(time.monotonic() - block_started)
        append(execution / "block-log.jsonl", lock,
               {"block": block, "finished_at": r3.now(), "seconds": round(durations[-1], 3),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "errors": dict(errors), "budget_stops": dict(budget_stops)})
        if errors:
            stop_reason = f"arm stopped in block {block}: {errors}"
            break
        if budget_stops:
            stop_reason = f"budget spent inside block {block}: {budget_stops}"
            break
    summary = realised(root, plan, providers)
    summary.update(stop_reason=stop_reason, finished_at=r3.now(),
                   budget_seconds=budget_seconds, study_protocol_sha256=plan_hash,
                   wall_clock_seconds=round(time.monotonic() - started, 3),
                   block_seconds=[round(value, 3) for value in durations],
                   errors=dict(errors), budget_stops=dict(budget_stops))
    r3.write(execution / "summary.json", summary)
    return summary


def realised(root, plan, providers):
    """Denominators actually attempted, from the receipts on disk."""
    root = Path(root).resolve()
    receipts = []
    for provider in providers:
        path = root / "execution" / (provider + ".jsonl")
        if path.exists():
            receipts += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    per_block = defaultdict(list)
    for receipt in receipts:
        per_block[receipt["block"]].append(receipt)
    planned_per_block = defaultdict(int)
    for row in plan["trajectories"]:
        if row["provider"] in providers:
            planned_per_block[row["block"]] += 1
    cells = defaultdict(int)
    for receipt in receipts:
        if receipt["run_kind"] == "primary":
            cells[f"{receipt['provider']}/{receipt['condition']['history']}/"
                  f"{temperature_tag(receipt['temperature'])}"] += 1
    return {"providers_attempted": list(providers),
            "planned_trajectories": plan["planned_trajectories"],
            "attempted_trajectories": len(receipts),
            "generation_calls_recorded": sum(receipt["turns"] for receipt in receipts),
            "verifications_passed": sum(receipt["verification_passed"] for receipt in receipts),
            "complete_blocks": sorted(block for block, rows in per_block.items()
                                      if len(rows) == planned_per_block[block]),
            "incomplete_blocks": sorted(block for block, rows in per_block.items()
                                        if len(rows) != planned_per_block[block]),
            "primary_cell_counts": dict(sorted(cells.items())),
            "determinism_reruns_attempted": sum(r["run_kind"] == "determinism_rerun" for r in receipts),
            "statuses": {status: sum(r["status"] == status for r in receipts)
                         for status in sorted({r["status"] for r in receipts})}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "worker", "execute"))
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", nargs="?", help="Scheduled slot directory for the worker mode")
    parser.add_argument("--world", action="append", default=[], help="Repeat five times, from R05's frozen protocol")
    parser.add_argument("--r03-root", type=Path, default=ROOT / "data/freight-ablation-round3")
    parser.add_argument("--r05-protocol", type=Path)
    parser.add_argument("--provider", action="append", choices=sorted(r3.MODELS), default=[])
    parser.add_argument("--endpoint-gemma", default=ENDPOINTS["gemma"])
    parser.add_argument("--endpoint-qwen", default=ENDPOINTS["qwen"])
    parser.add_argument("--budget-seconds", type=int, default=BUDGET_SECONDS)
    args = parser.parse_args()
    endpoints = {"gemma": args.endpoint_gemma, "qwen": args.endpoint_qwen}
    if args.mode == "prepare":
        references = {"r03": args.r03_root / "study-protocol.json"}
        if args.r05_protocol is not None:
            references["r05"] = args.r05_protocol
        plan = prepare(args.root, args.world, args.r03_root, references)
        print(r3.canonical({"case_ids": plan["case_ids"], "frozen_at": plan["frozen_at"],
                            "planned_trajectories": plan["planned_trajectories"],
                            "seed_disjointness": plan["seed_disjointness"]["checked"],
                            "determinism_world": plan["determinism_check"]["world"]}))
    elif args.mode == "worker":
        plan = read(Path(args.root).resolve() / "study-protocol.json")
        print(r3.canonical(run_slot(args.root, find_row(plan, args.directory), endpoints)))
    else:
        providers = args.provider or list(r3.MODELS)
        print(json.dumps(execute(args.root, providers, endpoints, args.budget_seconds), indent=2))


if __name__ == "__main__":
    main()
