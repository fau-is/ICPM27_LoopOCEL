"""Build an offline sequence explorer or export a pinned OCEL projection."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import tarfile

from .model import CLASSES, PRESETS, compile_log, project_view


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def render_html(template, css, js, bundle):
    """Substitute template slots once, without reinterpreting captured strings."""
    data = json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    data = data.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    values = {"SEQUENCE_DATA": data, "SEQUENCE_CSS": css, "SEQUENCE_JS": js}
    return re.sub(r"__(SEQUENCE_DATA|SEQUENCE_CSS|SEQUENCE_JS)__", lambda match: values[match[1]], template)


def study_logs(root):
    """Read saved evidence directly or from the provider archives, without extraction."""
    root = Path(root).resolve()
    protocol = json.loads((root / "study-protocol.json").read_text())
    entries = [entry for entry in protocol["trajectories"] if entry.get("cohort", "formal") == "formal"]
    missing = {entry["directory"] for entry in entries if not (root / entry["directory"] / "loopocel.json").exists()}
    cached = {}
    if missing:
        for provider in sorted({e["provider"] for e in entries if e["directory"] in missing}):
            archive_path = root / "archives" / f"{provider}-trajectories.tar.gz"
            manifest_path = archive_path.with_suffix(".gz.manifest.json")
            manifest = json.loads(manifest_path.read_text())
            if sha(archive_path.read_bytes()) != manifest["archive_sha256"]:
                raise ValueError(f"Archive SHA-256 mismatch: {archive_path}")
            with tarfile.open(archive_path, "r|gz") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    p = Path(member.name)
                    if str(p.parent) in missing and p.name in ("loopocel.json", "run-result.json"):
                        data = archive.extractfile(member).read()
                        if sha(data) != manifest["files"][member.name]["sha256"]:
                            raise ValueError(f"Archive member mismatch: {member.name}")
                        cached[member.name] = data
    for entry in entries:
        directory = entry["directory"]
        resolved = (root / directory).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Study directory escapes its root: {directory}")
        log_path = resolved / "loopocel.json"
        name = directory + "/loopocel.json"
        raw = log_path.read_bytes() if log_path.exists() else cached[name]
        result_path = resolved / "run-result.json"
        result_raw = result_path.read_bytes() if result_path.exists() else cached.get(directory + "/run-result.json")
        result = json.loads(result_raw) if result_raw else {}
        # These labels annotate the catalogue only. Turn structure, paths, state
        # revisions and response content are derived solely from the OCEL bytes.
        condition = entry["condition"]
        metadata = {"study": root.name, "provider": entry["provider"], "case_id": entry["case_id"],
                    "disclosure": condition["disclosure"], "history": condition["history"],
                    "skill": condition.get("skill", "none"), "model": entry["model"],
                    "status": result.get("status", "unavailable"),
                    "business_success": result.get("business_success")}
        log_id = root.name + "/" + directory.removeprefix("trajectories/")
        source = {"path": str(log_path), "sha256": sha(raw), "study_protocol_sha256": sha((root / "study-protocol.json").read_bytes()),
                  "storage": "file" if log_path.exists() else "provider archive"}
        if not log_path.exists():
            source.update(archive_path=str(root / "archives" / f"{entry['provider']}-trajectories.tar.gz"),
                          archive_member=name)
        yield json.loads(raw), log_id, source, metadata


def build(studies, output):
    output = Path(output)
    logs, ids, classes = [], set(), Counter()
    for study in studies:
        for raw, log_id, source, metadata in study_logs(study):
            if log_id in ids:
                raise ValueError(f"Duplicate log identity: {log_id}")
            ids.add(log_id)
            compiled = compile_log(raw, log_id, source, metadata)
            compiled["label"] = (f"{metadata['provider'].title()} · {metadata['case_id']} · "
                                 f"{metadata['disclosure']} / {metadata['history']} · {metadata['skill']}")
            # Every raw Turn must remain represented, including failed Responses.
            raw_turns = {o["id"] for o in raw["objects"] if o["type"] == "Turn"}
            if raw_turns != {t["id"] for t in compiled["turns"]}:
                raise ValueError(f"Turn conservation failure: {log_id}")
            for preset in PRESETS:
                projected = project_view(compiled, {"preset": preset})
                if set(projected["selected_turn_ids"]) != raw_turns:
                    raise ValueError(f"Unfiltered projection lost a Turn: {log_id}")
            classes.update(o["type"] for o in raw["objects"])
            logs.append(compiled)
    logs.sort(key=lambda log: log["id"])
    summary = {"log_count": len(logs), "turn_count": sum(len(log["turns"]) for log in logs),
               "object_count": sum(len(log["objects"]) for log in logs),
               "event_count": sum(len(log["events"]) for log in logs),
               "unassigned_event_count": sum(len(log["unassigned_event_ids"]) for log in logs),
               "object_classes": {c: classes[c] for c in CLASSES},
               "failed_turn_count": sum(t["status"] == "failed" for log in logs for t in log["turns"])}
    bundle = {"version": "loopocel-sequence-view/1", "generated_at": datetime.now(timezone.utc).isoformat(),
              "logs": logs, "summary": summary}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "dataset.json", bundle)
    here = Path(__file__).parent
    template = (here / "viewer.html").read_text()
    css, js = (here / "viewer.css").read_text(), (here / "viewer.js").read_text()
    html = render_html(template, css, js, bundle)
    (output / "index.html").write_text(html, encoding="utf-8")
    manifest = {"version": bundle["version"], "generated_at": bundle["generated_at"], "summary": summary,
                "source_logs": [{"id": log["id"], **log["source"]} for log in logs],
                "derived_artifacts": {name: {"sha256": sha((output / name).read_bytes()), "bytes": (output / name).stat().st_size}
                                      for name in ("dataset.json", "index.html")},
                "code_sha256": {name: sha((here / name).read_bytes())
                                for name in ("model.py", "cli.py", "viewer.html", "viewer.js", "viewer.css")},
                "checks": {"all_raw_turns_preserved": True, "all_three_presets_preserve_unfiltered_turns": True},
                "semantics": "Pins match a Turn context; time/adjacency alone never creates relationships. ActOn is involvement, not a write. IDs are scoped to one log."}
    write_json(output / "manifest.json", manifest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    builder = sub.add_parser("build", help="Build an offline explorer from saved freight study roots")
    builder.add_argument("--study", action="append", type=Path, required=True)
    builder.add_argument("--output", type=Path, required=True)
    projection = sub.add_parser("project", help="Export a projection from one native LoopOCEL JSON")
    projection.add_argument("input", type=Path)
    projection.add_argument("--preset", choices=[*PRESETS, "custom"], default="prompt-response-process")
    projection.add_argument("--object", action="append", default=[], dest="object_ids")
    projection.add_argument("--event", action="append", default=[], dest="event_ids")
    projection.add_argument("--object-type", action="append", default=[], choices=CLASSES, dest="object_types")
    projection.add_argument("--event-type", action="append", default=[], dest="event_types")
    projection.add_argument("--class", action="append", choices=CLASSES, dest="classes")
    projection.add_argument("--match", choices=("any", "all"), default="any")
    projection.add_argument("--include-history", action="store_true")
    projection.add_argument("--context", action="store_true")
    projection.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build(args.study, args.output), indent=2))
    else:
        if args.classes and args.preset != "custom":
            parser.error("--class requires --preset custom")
        raw = args.input.read_bytes()
        compiled = compile_log(json.loads(raw), args.input.parent.name,
                               {"path": str(args.input.resolve()), "sha256": sha(raw)})
        query = {key: getattr(args, key) for key in ("preset", "object_ids", "event_ids", "object_types", "event_types",
                                                    "match", "include_history", "context")}
        if args.classes:
            query["classes"] = args.classes
        result = project_view(compiled, query)
        write_json(args.output, result)
        print(json.dumps({"selected_turns": result["selected_turn_ids"], "matched_turns": result["matched_turn_ids"]}))


if __name__ == "__main__":
    main()
