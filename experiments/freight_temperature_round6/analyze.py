"""Descriptive R06 analysis: temperature against the full/headless contrast.

First, per provider and temperature: business success, completion, Turn-cap
and repeated-information-request counts for full and headless history, plus
the paired full-versus-headless contrast at R03's landmarks. Second,
within-cell variability between replicates of the same
input, in the same units, reported beside the between-condition contrast and
never subtracted from it.

Evidence discipline. Every semantic vessel role comes from the frozen case spec
whose SHA-256 is in the study protocol, not from the per-trajectory
``protocol.json``; an independent review found R03's analysis reading that
unhashed copy. ``manifest_check`` additionally binds each trajectory's captured
protocol, its role map and its frozen world to the hashes recorded when the
trajectory was captured, and refuses to analyse tampered evidence.

R03's graph decoder, landmark recovery and process metrics are reused by import.
Reference studies (R03 at temperature 0.7, R05's replicates at 0.7) are read
read-only through the same code path and reported in their own rows; they are
never pooled with R06 data.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path

_ROUND3 = Path(__file__).resolve().parents[1] / "freight_ablation_round3"


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _module("r06_frozen_round3_analysis", _ROUND3 / "analyze.py")
process = _module("r06_frozen_round3_process", _ROUND3 / "summarize_process.py")

DISCLOSURE = "narrow"
HISTORIES = ("full", "headless")
BOOTSTRAP_SEED = 20260919
BOOTSTRAP_ITERATIONS = 2000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(base.canonical(value).encode()).hexdigest()


def manifest_check(root):
    """Reject any trajectory whose captured evidence no longer matches its hashes."""
    root = Path(root).resolve()
    plan = base.read_json(root / "study-protocol.json")
    path = root / "execution" / "evidence-manifest.jsonl"
    base.require(path.exists(), f"Missing evidence manifest: {path}")
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    scheduled = {row["directory"]: row for row in plan["trajectories"]}
    seen, checked_files = set(), 0
    for entry in entries:
        directory = entry["directory"]
        base.require(directory in scheduled, f"Manifest names an unscheduled slot: {directory}")
        base.require(directory not in seen, f"Manifest records {directory} twice")
        seen.add(directory)
        for name, expected in entry["files"].items():
            actual = sha(root / directory / name)
            base.require(actual == expected, f"Captured evidence changed after the run: {directory}/{name}")
            checked_files += 1
        protocol = base.read_json(root / directory / "protocol.json")
        roles = protocol["scenario"]["role_by_object"]
        base.require(digest(roles) == entry["role_map_sha256"],
                     f"Per-trajectory role map differs from its recorded hash: {directory}")
        case_path = root / entry["case_file"]
        case_id = scheduled[directory]["case_id"]
        base.require(sha(case_path) == entry["case_sha256"],
                     f"Frozen world changed after the run: {entry['case_file']}")
        base.require(sha(case_path) == plan["case_hashes"][case_id],
                     f"Frozen world differs from the study protocol: {entry['case_file']}")
        base.require(base.read_json(case_path)["role_by_object"] == roles,
                     f"Captured role map differs from the frozen world: {directory}")
        base.require(protocol["study_protocol_sha256"] == entry["study_protocol_sha256"],
                     f"Recorded study-protocol hash changed: {directory}")
    completed = {row["directory"] for row in plan["trajectories"]
                 if (root / row["directory"] / "run-result.json").exists()}
    missing = sorted(completed - seen)
    base.require(not missing, f"Completed trajectories absent from the manifest: {missing}")
    return {"manifest": str(path.relative_to(root)), "entries": len(entries),
            "files_rehashed": checked_files, "completed_trajectories": len(completed),
            "role_maps_bound_to_frozen_world": len(entries),
            "scope": "Protocol, capture, OCEL, role map and frozen world are bound by SHA-256; "
                     "verification.json is excluded because re-verification rewrites it."}


def scheduled_temperature(plan, entry):
    if "temperature" in entry:
        return entry["temperature"]
    for key in ("sampling", "sampling_base"):
        if key in plan and "temperature" in plan[key]:
            return plan[key]["temperature"]
    raise ValueError("Study protocol declares no requested temperature")


def observed_temperatures(view):
    values = set()
    for oid, obj in view["objects"].items():
        if obj["type"] != "Prompt":
            continue
        parameters = view["payloads"][oid].get("parameters", {})
        base.require("temperature" in parameters, f"Prompt without a captured temperature: {oid}")
        values.add(parameters["temperature"])
    return values


def read_trajectory(root, plan, entry, case, study):
    directory = root / entry["directory"]
    row = {"study": study, "directory": entry["directory"], "provider": entry["provider"],
           "model": entry.get("model"), "case_id": entry["case_id"],
           "history": entry["condition"]["history"], "replicate": entry.get("replicate", 1),
           "run_kind": entry.get("run_kind", "primary"), "seed": entry["seed"],
           "scheduled_temperature": scheduled_temperature(plan, entry),
           "archetype": case.get("archetype", "unspecified")}
    result_path, log_path = directory / "run-result.json", directory / "loopocel.json"
    result = base.read_json(result_path) if result_path.exists() else {}
    row["status"] = result.get("status", "missing_result" if directory.exists() else "not_started")
    row["business_success"] = result.get("business_success")
    if not log_path.exists():
        outcome = "missing_ocel:" + row["status"]
        row.update(ocel_present=False, temperature=row["scheduled_temperature"],
                   temperature_source="schedule", temperatures_observed=[],
                   temperature_matches_schedule=None, turns=result.get("turns"), metrics=None,
                   landmarks={key: {"tool": outcome, "semantic": outcome, "turn_id": None}
                              for key in base.METRICS})
        return row
    log = base.read_json(log_path)
    view = base.graph_view(log)
    index_path = directory / "decision-index.json"
    base.require(index_path.exists(), f"OCEL exists without a landmark index: {entry['directory']}")
    index = base.read_json(index_path)
    base.require(set(index["landmarks"]) == set(base.LANDMARKS), "Unexpected landmark index keys")
    derived = base.graph_landmarks(view)
    base.require({key: derived[key] for key in base.LANDMARKS} == index["landmarks"],
                 f"Declared landmark index differs from the OCEL graph: {entry['directory']}")
    roles = case["role_by_object"]
    observed = observed_temperatures(view)
    base.require(len(observed) == 1, f"Trajectory mixes temperatures: {entry['directory']} {sorted(observed)}")
    if row["history"] == "headless":
        base.require(view["counts"]["History"] == 0, f"Headless trajectory contains History: {entry['directory']}")
    row.update(ocel_present=True, temperature=next(iter(observed)), temperature_source="ocel",
               temperatures_observed=sorted(observed),
               temperature_matches_schedule=next(iter(observed)) == row["scheduled_temperature"],
               turns=view["counts"]["Turn"], metrics=process.metrics(log, case),
               landmarks={key: base.turn_decision(view, derived[key], row["status"], roles)
                          for key in base.METRICS})
    return row


def collect(root, world_ids, study):
    """Read one study root, restricted to narrow disclosure and the R06 worlds."""
    root = Path(root).resolve()
    plan = base.read_json(root / "study-protocol.json")
    rows = []
    for entry in plan["trajectories"]:
        if entry.get("cohort", "formal") != "formal":
            continue
        condition = entry["condition"]
        if condition["disclosure"] != DISCLOSURE or condition["history"] not in HISTORIES:
            continue
        if entry["case_id"] not in world_ids:
            continue
        case_path = root / "cases" / (entry["case_id"] + ".json")
        base.require(sha(case_path) == plan["case_hashes"][entry["case_id"]],
                     f"Frozen world changed: {case_path}")
        rows.append(read_trajectory(root, plan, entry, base.read_json(case_path), study))
    base.require(bool(rows), f"No narrow-disclosure trajectories for {study} on these worlds")
    identities = [(r["provider"], r["history"], r["temperature"], r["replicate"], r["run_kind"],
                   r["case_id"]) for r in rows]
    base.require(len(set(identities)) == len(identities), f"Duplicate cell identity in {study}")
    return rows


def _metric_mean(items, name):
    values = [row["metrics"][name] for row in items if row["metrics"] is not None]
    return {"n_with_metrics": len(values), "total": sum(values),
            "mean": sum(values) / len(values) if values else None,
            "trajectories_with_any": sum(value > 0 for value in values)}


def cells(rows):
    """One row per study x provider x history x temperature over primary slots."""
    groups = defaultdict(list)
    for row in rows:
        if row["run_kind"] == "primary":
            groups[row["study"], row["provider"], row["history"], row["temperature"]].append(row)
    out = []
    for (study, provider, history, temperature), items in sorted(groups.items()):
        turns = [row["turns"] for row in items if row["turns"] is not None]
        out.append({"study": study, "provider": provider, "history": history,
                    "temperature": temperature, "n": len(items),
                    "worlds": len({row["case_id"] for row in items}),
                    "replicates": sorted({row["replicate"] for row in items}),
                    "ocel_logs": sum(row["ocel_present"] for row in items),
                    "business_success_true": sum(row["business_success"] is True for row in items),
                    "business_success_false": sum(row["business_success"] is False for row in items),
                    "business_success_unknown": sum(row["business_success"] is None for row in items),
                    "completed": sum(row["status"] == "completed" for row in items),
                    "turn_limit": sum(row["status"] == "turn_limit" for row in items),
                    "statuses": base.distribution([row["status"] for row in items]),
                    "turns_mean": sum(turns) / len(turns) if turns else None,
                    "turns_min_max": [min(turns), max(turns)] if turns else None,
                    "repeated_information_requests": _metric_mean(items, "repeated_information_requests"),
                    "information_requests": _metric_mean(items, "information_requests"),
                    "landmarks": {key: base.distribution([row["landmarks"][key]["semantic"] for row in items])
                                  for key in base.METRICS}})
    return out


def _paired(left, right, worlds, iterations):
    return {key: base.paired_contrast([left[c]["landmarks"][key]["semantic"] for c in worlds],
                                      [right[c]["landmarks"][key]["semantic"] for c in worlds],
                                      iterations=iterations, seed=BOOTSTRAP_SEED)
            for key in base.METRICS}


def _success_disagreement(left, right, worlds):
    return {"n_worlds": len(worlds),
            "disagreements": sum(left[c]["business_success"] != right[c]["business_success"] for c in worlds),
            "left_true": sum(left[c]["business_success"] is True for c in worlds),
            "right_true": sum(right[c]["business_success"] is True for c in worlds)}


def variability(rows, iterations):
    """Same-input variability: replicate against replicate inside one cell.

    Only replicates that actually produced a recorded trajectory take part. A slot
    that was never started is reported as missing evidence, never as a
    disagreement; capped and failed trajectories with a log do take part.
    """
    groups, planned = defaultdict(lambda: defaultdict(dict)), defaultdict(set)
    for row in rows:
        if row["run_kind"] != "primary":
            continue
        cell = (row["study"], row["provider"], row["history"], row["temperature"])
        planned[cell].add(row["replicate"])
        if row["ocel_present"]:
            groups[cell][row["replicate"]][row["case_id"]] = row
    out = []
    for cell in sorted(planned):
        study, provider, history, temperature = cell
        by_replicate = groups[cell]
        replicates = sorted(by_replicate)
        entry = {"study": study, "provider": provider, "history": history,
                 "temperature": temperature, "scheduled_replicates": sorted(planned[cell]),
                 "k": len(planned[cell]), "replicates_with_evidence": replicates,
                 "replicates_without_evidence": sorted(planned[cell] - set(replicates))}
        if len(replicates) < 2:
            entry.update(computable=False,
                         reason=("k = 1 cell: same-input variability is not estimable here"
                                 if len(planned[cell]) < 2 else
                                 "fewer than two replicate indices produced recorded trajectories"))
            out.append(entry)
            continue
        worlds = sorted(set.intersection(*(set(by_replicate[r]) for r in replicates)))
        if not worlds:
            entry.update(computable=False, shared_worlds=0,
                         reason="the recorded replicates share no world in this cell")
            out.append(entry)
            continue
        unstable = [world for world in worlds
                    if len({by_replicate[r][world]["business_success"] for r in replicates}) > 1]
        entry.update(computable=True, shared_worlds=len(worlds),
                     worlds_with_business_success_disagreement=len(unstable),
                     unstable_worlds=unstable,
                     pairs=[{"replicates": [a, b],
                             "business_success": _success_disagreement(by_replicate[a], by_replicate[b], worlds),
                             "landmarks": _paired(by_replicate[a], by_replicate[b], worlds, iterations)}
                            for a, b in combinations(replicates, 2)])
        out.append(entry)
    return out


def history_contrasts(rows, iterations):
    """Between-condition difference: full against headless inside one replicate.

    Reported in the same units as ``variability`` and beside it; the two are never
    subtracted. Only recorded trajectories take part.
    """
    groups, planned = defaultdict(lambda: defaultdict(dict)), defaultdict(int)
    for row in rows:
        if row["run_kind"] != "primary":
            continue
        cell = (row["study"], row["provider"], row["temperature"], row["replicate"])
        planned[cell] += 1
        if row["ocel_present"]:
            groups[cell][row["history"]][row["case_id"]] = row
    out = []
    for cell in sorted(planned):
        study, provider, temperature, replicate = cell
        by_history = groups[cell]
        entry = {"study": study, "provider": provider, "temperature": temperature,
                 "replicate": replicate, "histories": sorted(by_history),
                 "scheduled_slots": planned[cell],
                 "slots_with_evidence": sum(len(worlds) for worlds in by_history.values())}
        if set(by_history) != set(HISTORIES):
            entry.update(computable=False,
                         reason="one history arm has no recorded trajectory in this replicate index")
            out.append(entry)
            continue
        full, headless = by_history["full"], by_history["headless"]
        worlds = sorted(set(full) & set(headless))
        if not worlds:
            entry.update(computable=False, n_worlds=0,
                         reason="the two history arms share no world in this replicate index")
            out.append(entry)
            continue
        entry.update(computable=True, n_worlds=len(worlds),
                     business_success=_success_disagreement(full, headless, worlds),
                     turn_limit={"full": sum(full[c]["status"] == "turn_limit" for c in worlds),
                                 "headless": sum(headless[c]["status"] == "turn_limit" for c in worlds)},
                     repeated_information_requests={
                         "full": _metric_mean([full[c] for c in worlds], "repeated_information_requests"),
                         "headless": _metric_mean([headless[c] for c in worlds], "repeated_information_requests")},
                     landmarks=_paired(full, headless, worlds, iterations))
        out.append(entry)
    return out


def write_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def reports(root, output, references=(), iterations=BOOTSTRAP_ITERATIONS):
    root, output = Path(root).resolve(), Path(output).resolve()
    manifest = manifest_check(root)
    plan = base.read_json(root / "study-protocol.json")
    worlds = list(plan["case_ids"])
    rows = collect(root, worlds, "r06")
    reference_rows, reference_notes = [], []
    for label, path in references:
        reference_rows += collect(path, worlds, label)
        reference_notes.append({"study": label, "root": str(path),
                                "study_protocol_sha256": sha(Path(path) / "study-protocol.json")})
    combined = rows + reference_rows
    output.mkdir(parents=True, exist_ok=True)
    cell_rows = cells(combined)
    summary = {
        "study": plan["version"], "study_protocol_sha256": sha(root / "study-protocol.json"),
        "worlds": worlds, "temperatures": plan["temperatures"],
        "reference_temperature": plan["reference_temperature"], "references": reference_notes,
        "manifest_check": manifest,
        "planned_trajectories": plan["planned_trajectories"],
        "r06_trajectories_read": len(rows),
        "r06_primary_trajectories": sum(row["run_kind"] == "primary" for row in rows),
        "r06_determinism_reruns": sum(row["run_kind"] == "determinism_rerun" for row in rows),
        "r06_ocel_logs": sum(row["ocel_present"] for row in rows),
        "temperature_agreement": {
            "rows_with_ocel": sum(row["ocel_present"] for row in rows),
            "captured_equals_scheduled": sum(row["temperature_matches_schedule"] is True for row in rows),
            "captured_differs_from_scheduled": sorted(row["directory"] for row in rows
                                                      if row["temperature_matches_schedule"] is False)},
        "cells": cell_rows, "within_cell_variability": variability(combined, iterations),
        "full_vs_headless": history_contrasts(combined, iterations),
        "bootstrap": {"iterations": iterations, "seed": BOOTSTRAP_SEED,
                      "resampling_unit": "world, paired across the two compared arms"},
        "limitations": [
            "Five authored worlds. Bootstrap intervals describe sensitivity across this set, not a population.",
            "Same-input variability between replicates and between-condition differences are reported "
            "side by side in the same units; they are never subtracted from one another.",
            "Temperature 0.7 rows come from R03 and R05 and are reported separately; no R06 cell is pooled with them.",
            "Determinism re-runs are excluded from the cell distributions and analysed only by the treatment audit.",
            "Failed, capped and invalid trajectories stay in every denominator; landmarks keep explicit not-reached outcomes.",
            "No significance test, model ranking, population claim or causal claim is made.",
        ]}
    base.write_json(output / "summary.json", summary)
    base.write_json(output / "trajectories.json", combined)
    base.write_json(output / "manifest-check.json", manifest)
    write_csv(output / "cells.csv",
              ("study", "provider", "history", "temperature", "n", "worlds", "ocel_logs",
               "business_success_true", "business_success_false", "business_success_unknown",
               "completed", "turn_limit", "turns_mean"), cell_rows)
    write_csv(output / "landmark-decisions.csv",
              ("study", "directory", "provider", "history", "temperature", "replicate", "run_kind",
               "case_id", "status", "landmark", "turn_id", "tool", "semantic"),
              [{**{key: row[key] for key in ("study", "directory", "provider", "history",
                                             "temperature", "replicate", "run_kind", "case_id", "status")},
                "landmark": landmark, **decision}
               for row in combined for landmark, decision in row["landmarks"].items()])
    write_csv(output / "replicate-variability.csv",
              ("study", "provider", "history", "temperature", "replicate_a", "replicate_b",
               "n_worlds", "business_success_disagreements", "landmark", "tv", "tv_low", "tv_high",
               "paired_disagreement"),
              [{"study": cell["study"], "provider": cell["provider"], "history": cell["history"],
                "temperature": cell["temperature"], "replicate_a": pair["replicates"][0],
                "replicate_b": pair["replicates"][1], "n_worlds": pair["business_success"]["n_worlds"],
                "business_success_disagreements": pair["business_success"]["disagreements"],
                "landmark": landmark, "tv": contrast["tv"],
                "tv_low": contrast["tv_bootstrap_percentile_95"][0],
                "tv_high": contrast["tv_bootstrap_percentile_95"][1],
                "paired_disagreement": contrast["paired_disagreement"]}
               for cell in summary["within_cell_variability"] if cell.get("computable")
               for pair in cell["pairs"] for landmark, contrast in pair["landmarks"].items()])
    write_csv(output / "history-contrasts.csv",
              ("study", "provider", "temperature", "replicate", "n_worlds", "landmark", "tv",
               "tv_low", "tv_high", "paired_disagreement", "full_success", "headless_success"),
              [{"study": cell["study"], "provider": cell["provider"], "temperature": cell["temperature"],
                "replicate": cell["replicate"], "n_worlds": cell["n_worlds"], "landmark": landmark,
                "tv": contrast["tv"], "tv_low": contrast["tv_bootstrap_percentile_95"][0],
                "tv_high": contrast["tv_bootstrap_percentile_95"][1],
                "paired_disagreement": contrast["paired_disagreement"],
                "full_success": cell["business_success"]["left_true"],
                "headless_success": cell["business_success"]["right_true"]}
               for cell in summary["full_vs_headless"] if cell.get("computable")
               for landmark, contrast in cell["landmarks"].items()])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", action="append", default=[],
                        metavar="LABEL=PATH", help="Read-only temperature-0.7 reference study root")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_ITERATIONS)
    args = parser.parse_args()
    references = []
    for item in args.reference:
        label, _, path = item.partition("=")
        if not label or not path:
            raise ValueError(f"Expected LABEL=PATH, got {item!r}")
        references.append((label, Path(path)))
    summary = reports(args.root, args.output or args.root / "analysis", references, args.bootstrap)
    print(json.dumps({key: summary[key] for key in
                      ("planned_trajectories", "r06_trajectories_read", "r06_primary_trajectories",
                       "r06_ocel_logs", "temperature_agreement")}, indent=2))


if __name__ == "__main__":
    main()
