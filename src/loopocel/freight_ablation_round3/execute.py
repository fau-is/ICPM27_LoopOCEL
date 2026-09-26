"""Run frozen slots in fresh processes, verifying each OCEL before continuing."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from loopocel.freight_ablation_round3.run import canonical, now, sha, write
from loopocel.freight_ablation_round3.verify import verify


def execute(root, provider):
    root = root.resolve()
    plan_path = root / "study-protocol.json"
    plan_hash = sha(plan_path)
    plan = json.loads(plan_path.read_text())
    receipts = root / "execution" / (provider + ".jsonl")
    receipts.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    for row in plan["trajectories"]:
        if row["provider"] != provider:
            continue
        if sha(plan_path) != plan_hash:
            raise RuntimeError("Frozen schedule changed")
        directory = root / row["directory"]
        if (directory / "verification.json").exists():
            if not json.loads((directory / "verification.json").read_text())["passed"]:
                raise RuntimeError(f"Prior failed verification needs audit: {directory}")
            continue
        if not directory.exists():
            log = root / "logs" / (provider + "-" + row["case_id"] + "-" + row["condition"]["disclosure"] + "-" + row["condition"]["history"] + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(ROOT / "src/loopocel/freight_ablation_round3/run.py"), "worker",
                str(root), row["directory"], "--provider", provider, "--case", row["case_id"],
                "--disclosure", row["condition"]["disclosure"], "--history", row["condition"]["history"],
                "--seed", str(row["seed"])]
            with log.open("w") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=2400, check=True)
        if not (directory / "run-result.json").exists():
            raise RuntimeError(f"Incomplete prior attempt requires audit, not replacement: {directory}")
        result = json.loads((directory / "run-result.json").read_text())
        checked = verify(directory)
        receipt = {"finished_at": now(), **row, "status": result["status"], "turns": result["turns"],
                   "business_success": result["business_success"], "verification_passed": checked["passed"]}
        with receipts.open("a") as stream:
            stream.write(canonical(receipt) + "\n")
        print(canonical(receipt), flush=True)
        if not checked["passed"]:
            raise RuntimeError(f"Capture integrity failed: {directory}")
        failures = failures + 1 if result["status"] in ("provider_error", "worker_error", "failed") else 0
        if failures >= 2:
            raise RuntimeError("Two consecutive infrastructure failures; all attempts retained")
    write(root / "execution" / (provider + "-completed.json"),
          {"provider": provider, "finished_at": now(), "study_protocol_sha256": plan_hash, "slots": 80})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("provider", choices=("qwen", "gemma"))
    args = parser.parse_args()
    execute(args.root, args.provider)
