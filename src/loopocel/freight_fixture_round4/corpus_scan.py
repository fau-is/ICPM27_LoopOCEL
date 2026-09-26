"""Run the OCEL-only staleness query over earlier rounds' frozen logs.

The scan is strictly read-only: it opens each `loopocel.json` in place and writes
only into the output directory given on the command line. Failed and censored
trajectories stay in the corpus and in every denominator.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopocel.freight_fixture_round4 import analysis   # noqa: E402

SUMMARY_KEYS = ("result_object_pairs", "pairs_differing_at_reception", "admission_pairs",
                "admission_pairs_differing", "admission_pairs_became_outdated",
                "became_outdated_without_execution", "became_outdated_with_execution",
                "incomparable_receptions", "incomparable_admissions")


def scan_log(path: Path, label: dict) -> dict:
    path = Path(path)
    row = {"log": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **label}
    status_path = path.parent / "run-result.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text())
        row["run_status"] = status.get("status")
        row["turns"] = status.get("turns")
    try:
        found = analysis.stale_descriptions(json.loads(path.read_text()))
    except (analysis.QueryError, KeyError, TypeError, ValueError) as exc:
        row["scan_error"] = f"{type(exc).__name__}: {exc}"
        return row
    row.update({key: found[key] for key in SUMMARY_KEYS})
    row["differing_admissions"] = [
        {"result": entry["result"], "object": entry["object"], "prompt": entry["prompt"],
         "path": entry["path"], "event": entry["event"], "time": entry["time"],
         "differences": entry["differences"],
         "differed_at_reception": entry.get("differed_at_reception"),
         "became_outdated": entry.get("became_outdated"),
         "changed_by_execution": entry.get("changed_by_execution")}
        for entry in found["differing_admissions"]]
    return row


def _round3_rows(root: Path, skill: bool) -> list[tuple[Path, dict]]:
    rows = []
    for log in sorted(root.glob("trajectories/*/*/*/loopocel.json")):
        provider, label, case = log.parts[-4], log.parts[-3], log.parts[-2]
        parts = label.split("-")
        rows.append((log, {"corpus": "round3-skill" if skill else "round3",
                           "provider": provider, "disclosure": parts[0],
                           "history": parts[1], "skill": skill,
                           "cell": f"{provider}/{label}", "case": case}))
    return rows


def scan(witness: Path, round3_roots: list[Path], output: Path) -> dict:
    rows = [scan_log(witness, {"corpus": "round1-witness", "cell": "round1/gemma-04",
                               "case": witness.parent.name})]
    for root in round3_roots:
        rows.extend(scan_log(log, label)
                    for log, label in _round3_rows(Path(root), "skill" in Path(root).name))
    cells: dict[str, dict] = defaultdict(lambda: {"logs": 0, "scan_errors": 0,
                                                 "logs_with_differing_admissions": 0,
                                                 **{key: 0 for key in SUMMARY_KEYS}})
    for row in rows:
        cell = cells[row["cell"]]
        cell["logs"] += 1
        if "scan_error" in row:
            cell["scan_errors"] += 1
            continue
        for key in SUMMARY_KEYS:
            cell[key] += row[key]
        if row["admission_pairs_differing"]:
            cell["logs_with_differing_admissions"] += 1
    totals = {key: sum(cell[key] for cell in cells.values()) for key in SUMMARY_KEYS}
    totals.update(logs=len(rows),
                  scan_errors=sum(cell["scan_errors"] for cell in cells.values()),
                  logs_with_differing_admissions=sum(
                      cell["logs_with_differing_admissions"] for cell in cells.values()))
    report = {
        "query": "src/loopocel/freight_fixture_round4/analysis.py: stale_descriptions",
        "read_only": "Frozen evidence was opened in place; nothing under results/ was written.",
        "corpora": {"round1_witness": str(witness),
                    "round3_roots": [str(root) for root in round3_roots]},
        "totals": totals,
        "cells": {cell: dict(value) for cell, value in sorted(cells.items())},
        "logs": rows,
        "scope": ("Counts differences between a returned description and the independently "
                  "recorded state of the same object; a difference is not by itself evidence "
                  "of a stale cache, a wrong result or any model behaviour."),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", type=Path,
                        default=ROOT / "data/freight-round1/gemma-04/loopocel.json")
    parser.add_argument("--round3", type=Path, nargs="*", default=[
        ROOT / "data/freight-ablation-round3",
        ROOT / "data/freight-ablation-round3-skill"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = scan(args.witness, list(args.round3), args.output)
    print(json.dumps({"totals": report["totals"],
                      "cells": {cell: {"logs": value["logs"],
                                       "admission_pairs": value["admission_pairs"],
                                       "differing": value["admission_pairs_differing"],
                                       "logs_with_differing":
                                           value["logs_with_differing_admissions"]}
                                for cell, value in report["cells"].items()}}, indent=2))


if __name__ == "__main__":
    main()
