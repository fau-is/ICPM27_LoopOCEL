"""Build the round-four evidence manifest: SHA-256 of code and outputs.

The manifest also records the determinism comparison between the two fixture
runs. It writes only the manifest file itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
CODE = ["experiments/freight_fixture_round4/__init__.py",
        "experiments/freight_fixture_round4/fixture.py",
        "experiments/freight_fixture_round4/analysis.py",
        "experiments/freight_fixture_round4/checks.py",
        "experiments/freight_fixture_round4/verify_fixture.py",
        "experiments/freight_fixture_round4/corpus_scan.py",
        "experiments/freight_fixture_round4/manifest.py",
        "experiments/freight_fixture_round4/tests_fixture.py",
        "experiments/freight_fixture_round4/tests_analysis.py",
        "experiments/freight_fixture_round4/tests_checks.py"]
REUSED = ["experiments/freight_round1/run.py",
          "experiments/freight_round1/convert.py",
          "experiments/freight_round1/verify.py",
          "experiments/freight_ablation_round3/scenario.py",
          "experiments/freight_ablation_round3/run.py"]
DETERMINISTIC_OUTPUTS = ("capture.jsonl", "harness-oracle.json", "loopocel.json",
                         "run-result.json", "service.jsonl", "exogenous/service.jsonl",
                         "protocol.json", "fixture-source.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree(root: Path, base: Path) -> dict:
    return {str(path.relative_to(base)): sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def build(results: Path, output: Path) -> dict:
    results = Path(results)
    runs = sorted(path for path in (results / "fixture").glob("run-*") if path.is_dir())
    if len(runs) < 2:
        raise ValueError(f"Two fixture runs are required for the determinism section: {runs}")
    comparison = []
    for name in DETERMINISTIC_OUTPUTS:
        digests = {run.name: sha256(run / name) for run in runs}
        comparison.append({"file": name, "sha256_by_run": digests,
                           "identical": len(set(digests.values())) == 1})
    manifest = {
        "round": "freight-fixture-round4",
        "clock": ("Deterministic logical clock: origin 2026-09-19T00:00:00+00:00, one second "
                  "per capture or journal record. Timestamps order occurrences only."),
        "python": sys.version.split()[0],
        "code_sha256": {name: sha256(ROOT / name) for name in CODE},
        "reused_unchanged_sha256": {name: sha256(ROOT / name) for name in REUSED},
        "determinism": {"runs": [run.name for run in runs], "files": comparison,
                        "all_identical": all(row["identical"] for row in comparison)},
        "outputs_sha256": tree(results, results),
    }
    output = Path(output)
    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    manifest["outputs_sha256"][str(output.relative_to(results))] = "written by this manifest"
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.results, args.output)
    print(json.dumps({"files": len(manifest["outputs_sha256"]),
                      "determinism": manifest["determinism"]["all_identical"]}, indent=2))


if __name__ == "__main__":
    main()
