"""Verification driver for the round-four scripted fixture.

The driver composes the round-one verifier's own functions (schema validation,
OCEL-only reconstruction, oracle comparison, capture provenance, business
evidence, generic fault injection, native PM4Py route) with this round's new
independent checks and OCEL-only queries. It imports neither the fixture harness
nor the converter, so the verification chain never touches the code that
produced the record.

`freight_round1.verify.history_check` encodes round one's append-only policy and
presumes a Response in every Turn. It is reported for information under
`inapplicable_round1_checks` and replaced by `checks.carry_forward_history`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopocel.freight_round1 import verify as r1verify      # noqa: E402
from loopocel.freight_fixture_round4 import analysis        # noqa: E402
from loopocel.freight_fixture_round4 import checks          # noqa: E402

PROFILE = "freight-fixture-round4-verification/1"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def verify(run_directory: Path, output_directory: Path) -> dict:
    run_directory, output_directory = Path(run_directory), Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    ocel_path = run_directory / "loopocel.json"
    oracle_path = run_directory / "harness-oracle.json"
    capture_path = run_directory / "capture.jsonl"
    agent_journal = run_directory / "service.jsonl"
    exogenous_journal = run_directory / "exogenous" / "service.jsonl"
    for path in (ocel_path, oracle_path, capture_path, agent_journal, exogenous_journal):
        if not path.is_file():
            raise FileNotFoundError(f"Required fixture evidence missing: {path}")
    ocel = json.loads(ocel_path.read_text())
    oracle = json.loads(oracle_path.read_text())

    report = {
        "profile": PROFILE,
        "reconstruction_input": "OCEL only; the oracle is consulted after decoding",
        "verifier_independence": ("verify_fixture, analysis and checks import neither "
                                  "fixture.py nor convert.py"),
        "inputs": {"loopocel.json": sha256(ocel_path), "harness-oracle.json": sha256(oracle_path),
                   "capture.jsonl": sha256(capture_path),
                   "service.jsonl": sha256(agent_journal),
                   "exogenous/service.jsonl": sha256(exogenous_journal)},
    }
    report["schema"] = r1verify.validate_schema(ocel, run_directory)

    try:
        recovered = r1verify.reconstruct(ocel)
        write(output_directory / "reconstructed.json", recovered)
        report["reconstruction"] = r1verify.compare_to_oracle(recovered, oracle)
        report["reconstruction"]["counts"] = {key: len(value) for key, value in recovered.items()}
        report["provenance"] = r1verify.provenance_check(recovered, capture_path)
        report["business_evidence"] = r1verify.business_evidence_check(ocel, agent_journal)
        report["negative_controls"] = r1verify.mutation_checks(ocel, oracle)
    except (r1verify.VerificationError, KeyError, TypeError, ValueError) as exc:
        report["reconstruction"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        history = r1verify.history_check(r1verify.reconstruct(ocel))
    except (r1verify.VerificationError, KeyError, TypeError, ValueError) as exc:
        history = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    report["inapplicable_round1_checks"] = {
        "uncompressed_history": history,
        "reason": ("round one's history_check presumes an append-only message list and a "
                   "Response in every Turn; this round has a failed Turn with no Response and "
                   "a carry-forward policy whose first Prompt is reused as a History source. "
                   "It is reported for information and is not part of `passed`."),
    }

    report["turn_outcomes"] = checks.turn_outcomes(ocel)
    report["request_disposition"] = checks.request_disposition(ocel)
    report["state_change_provenance"] = checks.state_change_provenance(
        ocel, agent_journal, exogenous_journal)
    report["result_journal"] = checks.result_journal(ocel, agent_journal)
    report["carry_forward_history"] = checks.carry_forward_history(ocel)
    report["coverage"] = analysis.coverage(ocel)
    report["three_associations"] = analysis.three_associations(ocel)
    report["staleness"] = analysis.stale_descriptions(ocel)
    report["fixture_fault_injection"] = checks.fault_injection(
        ocel, oracle, agent_journal, exogenous_journal)

    try:
        report["pm4py"] = r1verify.pm4py_check(ocel_path, ocel, oracle,
                                               output_directory=output_directory)
    except Exception as exc:                            # noqa: BLE001 - reported, not hidden
        report["pm4py"] = {"ingestion_passed": False, "ocdfg_discovery_passed": False,
                           "error": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()}
    report["pm4py_reconstruction_passed"] = report["pm4py"].get(
        "reconstruction_from_native_tables", {}).get("passed", False)

    required = ["schema", "reconstruction", "provenance", "business_evidence",
                "negative_controls", "turn_outcomes", "request_disposition",
                "state_change_provenance", "result_journal", "carry_forward_history",
                "fixture_fault_injection"]
    report["section_results"] = {name: bool(report.get(name, {}).get("passed"))
                                 for name in required}
    report["section_results"]["pm4py_ingestion"] = bool(report["pm4py"]["ingestion_passed"])
    report["section_results"]["pm4py_ocdfg"] = bool(report["pm4py"]["ocdfg_discovery_passed"])
    report["section_results"]["pm4py_reconstruction"] = report["pm4py_reconstruction_passed"]
    report["section_results"]["pm4py_qualified_graph_and_payload_preserved"] = bool(
        report["pm4py"].get("qualified_graph_and_payload_preserved", False))
    report["passed"] = all(report["section_results"].values())
    report["native_reader_lossless"] = False
    report["native_reader_lossless_scope"] = (
        "No full OCEL round-trip claim: initial object-attribute timestamps are absent from "
        "the native tables.")
    write(output_directory / "verification.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.run_directory, args.output)
    print(json.dumps({"passed": report["passed"],
                      "sections": report["section_results"]}, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
