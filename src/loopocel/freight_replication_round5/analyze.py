"""R05 analysis: within-cell variability of R03's narrow-disclosure history contrast.

Descriptive only: no significance tests and no population claims. Every attempted
trajectory is bound to the execution manifest by SHA-256 before it is read, the
per-trajectory protocol.json that carries the semantic role map included; R03's
analysis read that role map from an unhashed file. Landmark definitions, the OCEL
graph decoder and the process metrics are imported from R03 unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import loopocel.freight_ablation_round3.analyze as r3a  # noqa: E402
import loopocel.freight_ablation_round3.summarize_process as r3p  # noqa: E402

LANDMARKS = r3a.LANDMARKS
DIMENSIONS = ("tool", "semantic")
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 190919
SAME_INPUT_ESTIMATOR = "mean pairwise total variation over the replicate pairs of one cell"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(r3a.canonical(value).encode()).hexdigest()


def fail(message):
    raise ValueError(message)


def verify_manifest(root, manifest, study):
    """Rebind every recorded file, role map and protocol reference by SHA-256."""
    root = Path(root)
    if manifest["study_protocol_sha256"] != sha(root / "study-protocol.json"):
        fail("Execution manifest does not bind the present study-protocol.json")
    if manifest["freeze_receipt_sha256"] != sha(root / "execution" / "freeze-receipt.json"):
        fail("Execution manifest does not bind the present freeze receipt")
    freeze = manifest["freeze_receipt"]
    if freeze["study_protocol_sha256"] != manifest["study_protocol_sha256"]:
        fail("Freeze receipt and manifest disagree about the frozen study protocol")
    case_role_maps = {}
    for case_id in study["case_ids"]:
        path = root / "cases" / (case_id + ".json")
        if sha(path) != study["case_hashes"][case_id]:
            fail(f"Frozen case file changed: {case_id}")
        case_role_maps[case_id] = digest(r3a.read_json(path)["role_by_object"])
    files_checked, role_maps_checked = 0, 0
    for entry in manifest["trajectories"]:
        directory = root / entry["directory"]
        planned = study["trajectories"][entry["index"]]
        for key in ("provider", "case_id", "condition", "seed", "replicate", "directory"):
            if entry[key] != planned[key]:
                fail(f"Receipt disagrees with the frozen schedule: {entry['directory']} {key}")
        for name, expected in entry["files"].items():
            actual = sha(directory / name)
            if actual != expected:
                fail(f"Recorded evidence changed: {entry['directory']}/{name}")
            files_checked += 1
        if "protocol.json" not in entry["files"]:
            continue
        protocol = r3a.read_json(directory / "protocol.json")
        if protocol["study_protocol_sha256"] != manifest["study_protocol_sha256"]:
            fail(f"Trajectory protocol points at another study protocol: {entry['directory']}")
        role_map = digest(protocol["scenario"]["role_by_object"])
        if role_map != entry.get("role_map_sha256"):
            fail(f"Semantic role map differs from the manifest: {entry['directory']}")
        if role_map != case_role_maps[entry["case_id"]]:
            fail(f"Semantic role map differs from the frozen case file: {entry['directory']}")
        if protocol["seed"] != planned["seed"] or protocol["condition"] != planned["condition"]:
            fail(f"Trajectory protocol differs from the frozen schedule: {entry['directory']}")
        role_maps_checked += 1
    return {"passed": True, "manifest_recorded_at": manifest["recorded_at"],
            "trajectories": len(manifest["trajectories"]), "files_checked": files_checked,
            "role_maps_checked": role_maps_checked,
            "scope": "SHA-256 rebinding of manifest-recorded evidence, the per-trajectory protocol.json and its "
                     "semantic role map against the frozen case files. A mismatch is an error, never a warning."}


def trajectory_row(root, directory, planned, case_path):
    scenario = r3a.read_json(case_path)
    # R03's repaired reader takes semantic role maps only from frozen case definitions (review
    # finding D1). Both callers check case_path against the frozen case hashes before this point.
    row = r3a.read_trajectory(directory, root, planned,
                              case_roles={scenario["id"]: scenario["role_by_object"]})
    row["archetype"] = scenario["archetype"]
    row.update(repeated_information_requests=None, information_requests=None, turns_ocel=None,
               booked=None, optimal_booking=None, accepted_booking_role=None)
    if row["ocel_present"]:
        try:
            measured = r3p.metrics(r3a.read_json(Path(directory) / "loopocel.json"), scenario)
        except Exception as exc:
            row["process_metrics_error"] = f"{type(exc).__name__}: {exc}"
        else:
            row.update(repeated_information_requests=measured["repeated_information_requests"],
                       information_requests=measured["information_requests"], turns_ocel=measured["turns"],
                       booked=measured["booked"], optimal_booking=measured["optimal_booking"],
                       accepted_booking_role=measured["accepted_booking_role"])
    return row


def collect(root, manifest, study):
    root = Path(root)
    rows = []
    for entry in manifest["trajectories"]:
        planned = study["trajectories"][entry["index"]]
        row = trajectory_row(root, root / entry["directory"], planned,
                             root / "cases" / (entry["case_id"] + ".json"))
        row.update(study_id=study["version"], replicate=entry["replicate"], seed=entry["seed"],
                   r03_seed=entry["r03_seed"], index=entry["index"], exit_code=entry["exit_code"],
                   verification_passed=bool(entry["verification_passed"]),
                   verification_error=entry.get("verification_error"),
                   generation_requests=entry["generation_requests"],
                   generation_responses=entry["generation_responses"])
        rows.append(row)
    return rows


def reference_rows(r03_root, worlds, disclosure):
    """R03's single trajectory per slot for the same five worlds. Read-only, never pooled."""
    r03_root = Path(r03_root)
    plan = r3a.read_json(r03_root / "study-protocol.json")
    rows = []
    for planned in plan["trajectories"]:
        if planned["case_id"] not in worlds or planned["condition"]["disclosure"] != disclosure:
            continue
        case_path = r03_root / "cases" / (planned["case_id"] + ".json")
        if sha(case_path) != plan["case_hashes"][planned["case_id"]]:
            fail(f"R03 frozen case changed: {planned['case_id']}")
        row = trajectory_row(r03_root, r03_root / planned["directory"], planned, case_path)
        receipt = r03_root / planned["directory"] / "verification.json"
        row.update(study_id=plan["version"], replicate=0, seed=planned["seed"],
                   verification_passed=bool(r3a.read_json(receipt)["passed"]) if receipt.exists() else False)
        rows.append(row)
    return rows


def _numeric(values):
    known = [v for v in values if v is not None]
    return {"observed_n": len(known), "unknown_n": len(values) - len(known),
            "mean": sum(known) / len(known) if known else None,
            "min": min(known) if known else None, "max": max(known) if known else None,
            "values": list(values)}


def outcome_table(rows, reference):
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[(row["provider"], row["history"])].append(row)
    by_reference = defaultdict(list)
    for row in reference:
        by_reference[(row["provider"], row["history"])].append(row)
    table = []
    for key in sorted(set(by_cell) | set(by_reference)):
        provider, history = key
        items, refs = by_cell[key], by_reference[key]

        def cell(group):
            statuses = Counter(item["status"] for item in group)
            return {"n": len(group),
                    "business_success_true": sum(item["business_success"] is True for item in group),
                    "business_success_false": sum(item["business_success"] is False for item in group),
                    "business_success_unknown": sum(item["business_success"] is None for item in group),
                    "completed": statuses["completed"], "turn_limit": statuses["turn_limit"],
                    "statuses": dict(sorted(statuses.items())),
                    "verification_passed": sum(bool(item["verification_passed"]) for item in group),
                    "turns": _numeric([item["turns_ocel"] for item in group]),
                    "repeated_information_requests": _numeric(
                        [item["repeated_information_requests"] for item in group])}

        table.append({"provider": provider, "history": history, "replicates": cell(items),
                      "r03_reference": cell(refs) if refs else None,
                      "scope": "R03 reference is one trajectory per world, reported alongside and never pooled."})
    return table


def within_cell(rows, worlds):
    by_cell = defaultdict(dict)
    for row in rows:
        by_cell[(row["provider"], row["history"])].setdefault(row["case_id"], []).append(row)
    result = []
    for (provider, history), by_world in sorted(by_cell.items()):
        per_world, disagreeing = [], []
        for world in worlds:
            items = sorted(by_world.get(world, []), key=lambda r: r["replicate"])
            outcomes = [item["business_success"] for item in items]
            agrees = len(set(map(repr, outcomes))) <= 1
            if not agrees:
                disagreeing.append(world)
            per_world.append({
                "case_id": world, "n": len(items),
                "business_success": f"{sum(o is True for o in outcomes)}/{len(items)}",
                "business_success_values": outcomes,
                "replicates_agree_on_business_success": agrees,
                "statuses": dict(sorted(Counter(item["status"] for item in items).items())),
                "turns": _numeric([item["turns_ocel"] for item in items]),
                "repeated_information_requests": _numeric(
                    [item["repeated_information_requests"] for item in items])})
        result.append({
            "provider": provider, "history": history, "worlds": len(worlds),
            "worlds_disagreeing_on_business_success": len(disagreeing),
            "disagreeing_case_ids": disagreeing, "per_world": per_world,
            "turns_range_over_all_replicates": [min((w["turns"]["min"] for w in per_world
                                                     if w["turns"]["min"] is not None), default=None),
                                               max((w["turns"]["max"] for w in per_world
                                                    if w["turns"]["max"] is not None), default=None)],
            "repeated_information_requests_range_over_all_replicates": [
                min((w["repeated_information_requests"]["min"] for w in per_world
                     if w["repeated_information_requests"]["min"] is not None), default=None),
                max((w["repeated_information_requests"]["max"] for w in per_world
                     if w["repeated_information_requests"]["max"] is not None), default=None)]})
    return result


def _vectors(rows, worlds, provider, landmark, dimension):
    """label[history][replicate] = one label per world, in the frozen world order."""
    table = defaultdict(dict)
    for row in rows:
        if row["provider"] != provider:
            continue
        table[row["history"]].setdefault(row["replicate"], {})[row["case_id"]] = \
            row["landmarks"][landmark][dimension]
    out = {}
    for history, replicates in table.items():
        out[history] = {}
        for replicate, labels in replicates.items():
            if set(labels) != set(worlds):
                fail(f"Incomplete world coverage: {provider} {history} r{replicate}")
            out[history][replicate] = [labels[world] for world in worlds]
    return out


def _mean(values):
    return sum(values) / len(values) if values else None


def _same_input(vectors, indices):
    pairs = [r3a.total_variation([left[i] for i in indices], [right[i] for i in indices])
             for left, right in combinations(vectors, 2)]
    return _mean(pairs)


def _between(vectors, indices):
    return _mean([r3a.total_variation([left[i] for i in indices], [right[i] for i in indices])
                  for left, right in vectors])


def _interval(estimates):
    ordered = sorted(e for e in estimates if e is not None)
    if not ordered:
        return None
    last = len(ordered) - 1
    return [ordered[int(0.025 * last)], ordered[int(0.975 * last)]]


def decision_variability(rows, worlds, *, iterations=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED):
    providers = sorted({row["provider"] for row in rows})
    histories = sorted({row["history"] for row in rows})
    result = []
    for provider in providers:
        for landmark in LANDMARKS:
            for dimension in DIMENSIONS:
                table = _vectors(rows, worlds, provider, landmark, dimension)
                replicates = sorted(set.intersection(*(set(table[h]) for h in histories)))
                same_vectors = {h: [table[h][r] for r in replicates] for h in histories}
                paired = [(table["full"][r], table["headless"][r]) for r in replicates]
                order = list(range(len(worlds)))
                point = {"same_input_mean_pairwise_tv": {h: _same_input(same_vectors[h], order) for h in histories},
                         "between_condition_mean_tv_within_replicate": _between(paired, order)}
                rng = random.Random(seed)
                draws = {h: [] for h in histories}
                draws["between"] = []
                for _ in range(iterations):
                    indices = [rng.randrange(len(worlds)) for _ in worlds]
                    for h in histories:
                        draws[h].append(_same_input(same_vectors[h], indices))
                    draws["between"].append(_between(paired, indices))
                result.append({
                    "provider": provider, "landmark": landmark, "dimension": dimension,
                    "worlds": list(worlds), "replicate_indices": replicates,
                    "same_input_estimator": SAME_INPUT_ESTIMATOR,
                    "same_input_mean_pairwise_tv": point["same_input_mean_pairwise_tv"],
                    "same_input_tv_bootstrap_percentile_95": {h: _interval(draws[h]) for h in histories},
                    "same_input_replicate_pairs": {h: len(list(combinations(replicates, 2))) for h in histories},
                    "same_input_pairwise_detail": {h: [
                        {"replicates": [replicates[i], replicates[j]],
                         "tv": r3a.total_variation(same_vectors[h][i], same_vectors[h][j])}
                        for i, j in combinations(range(len(replicates)), 2)] for h in histories},
                    "between_condition_mean_tv_within_replicate": point["between_condition_mean_tv_within_replicate"],
                    "between_condition_tv_bootstrap_percentile_95": _interval(draws["between"]),
                    "between_condition_per_replicate": [
                        {"replicate": replicate,
                         "tv": r3a.total_variation(table["full"][replicate], table["headless"][replicate]),
                         "paired_disagreement": sum(a != b for a, b in zip(table["full"][replicate],
                                                                          table["headless"][replicate])) / len(worlds),
                         "full": table["full"][replicate], "headless": table["headless"][replicate]}
                        for replicate in replicates],
                    "bootstrap": {"iterations": iterations, "seed": seed, "unit": "world",
                                  "note": "Percentile interval over five worlds resampled with replacement. "
                                          "Five worlds give wide intervals; this is sensitivity across the "
                                          "authored set, not a population confidence statement."},
                    "reporting_rule": "Same-input and between-condition distances are reported side by side and "
                                      "never subtracted from one another."})
    return result


def reports(root, r03_root, output, *, iterations=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED):
    root, output = Path(root).resolve(), Path(output).resolve()
    study = r3a.read_json(root / "study-protocol.json")
    manifest = r3a.read_json(root / "execution-manifest.json")
    binding = verify_manifest(root, manifest, study)
    worlds = list(study["case_ids"])
    attempted = collect(root, manifest, study)
    complete = set(manifest["complete_replicate_indices"])
    analysed = [row for row in attempted if row["replicate"] in complete]
    excluded = [row["directory"] for row in attempted if row["replicate"] not in complete]
    reference = reference_rows(r03_root, worlds, study["disclosure"])
    output.mkdir(parents=True, exist_ok=True)
    fields = ("study_id", "directory", "provider", "model", "case_id", "archetype", "disclosure", "history",
              "replicate", "seed", "r03_seed", "status", "exit_code", "business_success", "turns", "turns_ocel",
              "information_requests", "repeated_information_requests", "booked", "optimal_booking",
              "accepted_booking_role", "terminal_booking_role", "verification_passed", "ocel_present",
              "generation_requests", "process_metrics_error")
    landmark_fields = tuple(f"{landmark}_{dimension}" for landmark in LANDMARKS for dimension in DIMENSIONS)

    def flatten(group):
        return [{**row, **{f"{landmark}_{dimension}": row["landmarks"][landmark][dimension]
                           for landmark in LANDMARKS for dimension in DIMENSIONS}} for row in group]

    r3a.write_csv(output / "trajectory-outcomes.csv", fields + landmark_fields, flatten(attempted))
    r3a.write_csv(output / "r03-reference-outcomes.csv", fields + landmark_fields, flatten(reference))
    outcomes = outcome_table(analysed, reference)
    variability = within_cell(analysed, worlds)
    decisions = decision_variability(analysed, worlds, iterations=iterations, seed=seed)
    r3a.write_json(output / "manifest-verification.json", binding)
    r3a.write_json(output / "outcome-table.json", outcomes)
    r3a.write_json(output / "within-cell-variability.json", variability)
    r3a.write_json(output / "decision-variability.json", decisions)
    summary = {
        "study_id": study["version"], "analysis_schema": "freight-replication-variability/1",
        "study_protocol_sha256": manifest["study_protocol_sha256"],
        "execution_manifest_sha256": sha(root / "execution-manifest.json"),
        "protocol_note_sha256": manifest["freeze_receipt"]["protocol_note_sha256"],
        "analysis_code_sha256": {name: sha(ROOT / name) for name in (
            "src/loopocel/freight_replication_round5/analyze.py",
            "src/loopocel/freight_ablation_round3/analyze.py",
            "src/loopocel/freight_ablation_round3/summarize_process.py")},
        "manifest_binding": binding,
        "worlds": worlds, "world_rule": study["world_rule"], "world_archetypes": study["case_archetypes"],
        "planned_replicates": study["replicates"], "realised_replicates": sorted(complete),
        "planned_trajectories": study["planned_trajectories"],
        "attempted_trajectories": len(attempted), "analysed_trajectories": len(analysed),
        "excluded_incomplete_replicate_index_trajectories": excluded,
        "generation_requests": manifest["generation_requests"],
        "generation_responses": manifest["generation_responses"],
        "verification_passed": sum(bool(row["verification_passed"]) for row in attempted),
        "verification_failed": [row["directory"] for row in attempted if not row["verification_passed"]],
        "ocel_logs": sum(row["ocel_present"] for row in attempted),
        "process_metrics_errors": [row["directory"] for row in attempted if "process_metrics_error" in row],
        "r03_reference_trajectories": len(reference),
        "r03_reference_verification_passed": sum(bool(row["verification_passed"]) for row in reference),
        "outcome_table": outcomes, "within_cell_variability": variability, "decision_variability": decisions,
        "scope": "Descriptive replication of one R03 cell pair on five of twenty authored worlds. No significance "
                 "test, no population inference, no causal claim. Failed, capped and invalid attempts are retained "
                 "in every denominator. The R03 single-trajectory values are a reference column, never pooled.",
    }
    r3a.write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--r03-root", type=Path, default=ROOT / "data/freight-ablation-round3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_ITERATIONS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    summary = reports(args.root, args.r03_root, args.output, iterations=args.bootstrap, seed=args.seed)
    print(r3a.canonical({key: summary[key] for key in (
        "realised_replicates", "attempted_trajectories", "analysed_trajectories",
        "verification_passed", "generation_requests")}))


if __name__ == "__main__":
    main()
