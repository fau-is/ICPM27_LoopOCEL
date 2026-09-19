"""Matched skill-addendum extension of the frozen freight context experiment.

The baseline analyzer is reused without edits. All guided scheduled attempts and
their matched narrow-disclosure controls remain in the denominator, including
unreached landmarks and incomplete/failed attempts. Prompt differences are
audited against the frozen literal skill addendum, not inferred from outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import random

_BASE = Path(__file__).with_name("analyze.py")
_spec = importlib.util.spec_from_file_location("freight_frozen_analysis", _BASE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
REPOSITORY = Path(__file__).resolve().parents[2]
require, read, write = base.require, base.read_json, base.write_json
OUTCOMES = ("business_success", "completed", "turn_cap", "turns", "rejections")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def frozen_skill(root):
    study = read(Path(root) / "study-protocol.json")
    skill = study["skill"]
    path = Path(skill["path"])
    if not path.is_absolute():
        path = REPOSITORY / path
    require(sha(path) == skill["sha256"], "Frozen skill file hash changed")
    require(text_sha(skill["addendum"]) == skill["addendum_sha256"], "Skill addendum hash differs")
    require(skill["addendum"] == "\n\n# Freight recovery guidance\n\n" + path.read_text(),
            "Frozen addendum differs from the declared literal skill file")
    return study, skill


def identity(row):
    return row["provider"], row["history"], row["case_id"]


def enrich(row, root):
    """Get resource use and rejection counts from actual OCEL objects."""
    row = dict(row)
    row["skill"] = "guided" if row.get("skill") == "guided" else "none"
    row["outcomes"] = {
        "business_success": int(row["business_success"]) if isinstance(row["business_success"], bool) else None,
        "completed": int(row["status"] == "completed") if row["status"] not in {"not_started", "missing_result", "running"} else None,
        "turn_cap": int(row["status"] == "turn_limit") if row["status"] not in {"not_started", "missing_result", "running"} else None,
        "turns": row["counts"]["Turn"] if row["counts"] else None,
        "rejections": None,
    }
    row["instruction_messages"] = None
    if not row["ocel_present"]:
        return row
    log = read(Path(root) / row["directory"] / "loopocel.json")
    rejected, pending = 0, 0
    instructions = []
    for obj in log["objects"]:
        attrs = [attr for attr in obj.get("attributes", []) if attr["name"] == "payload"]
        if obj["type"] == "Execution":
            payload = json.loads(max(attrs, key=lambda a: a["time"])["value"])
            outcome = payload["outcome"]
            pending += outcome == "pending"
            rejected += outcome not in {"success", "pending"}
        if obj["type"] == "Instruction":
            instructions.append(json.loads(attrs[0]["value"])["messages"])
    require(len(instructions) == 1, "Skill experiment requires one immutable base Instruction")
    row["instruction_messages"] = instructions[0]
    row["outcomes"]["rejections"] = rejected
    row["pending_executions"] = pending
    result_path = Path(root) / row["directory"] / "run-result.json"
    if result_path.exists():
        result = read(result_path)
        for key, actual in (("turns", row["outcomes"]["turns"]), ("rejected_requests", rejected)):
            if key in result:
                require(result[key] == actual, f"OCEL resource/outcome count differs from harness: {key}")
    return row


def audit_pair(guided, control, guided_root, baseline_root, skill, *, allow_incomplete=False):
    guided_path = Path(guided_root) / guided["directory"] / "protocol.json"
    control_path = Path(baseline_root) / control["directory"] / "protocol.json"
    if not guided_path.exists() or not control_path.exists():
        require(allow_incomplete, "A matched experiment protocol is missing")
        return {"status": "pending", "reason": "one or both protocols unavailable"}
    g, c = read(guided_path), read(control_path)
    require(g["condition"] == {**c["condition"], "skill": "guided"}, "Skill pair changes another condition")
    for key in ("provider", "model", "case_id", "seed", "max_turns", "sampling"):
        require(g[key] == c[key], f"Skill pair changes {key}")
    # The runtime keeps the initial business world in its OCEL checkpoint, not
    # in the scenario metadata. Its content and restored-state hashes are
    # compared below; requiring an embedded initial_objects field would reject
    # the actual frozen protocol while only accepting an invented fixture.
    for key in ("task_instruction", "output_schema", "role_by_object"):
        require(g["scenario"][key] == c["scenario"][key], f"Skill pair changes scenario.{key}")
    for key in ("sha256", "initial_state_sha256"):
        require(g["source_checkpoint"][key] == c["source_checkpoint"][key], f"Skill pair changes source-world {key}")
    gb, cb = g["base_messages"], c["base_messages"]
    require(len(gb) == len(cb) and len(cb) >= 2, "Skill pair changes message count")
    require(gb[0]["role"] == cb[0]["role"] == "system", "Skill must be a system Instruction addendum")
    require({k: v for k, v in gb[0].items() if k != "content"} ==
            {k: v for k, v in cb[0].items() if k != "content"}, "Skill changes system message metadata")
    require(gb[0]["content"] == cb[0]["content"] + skill["addendum"], "Guided system differs beyond exact addendum")
    require(gb[1:] == cb[1:], "Skill changes task/user message content")
    if "baseline_system_sha256" in skill:
        require(text_sha(cb[0]["content"]) == skill["baseline_system_sha256"], "Baseline system differs from skill freeze")
    for row, declared, label in ((guided, gb, "guided"), (control, cb, "baseline")):
        if row["ocel_present"]:
            require(row["instruction_messages"] == declared, f"OCEL {label} Instruction differs from protocol")
    if "skill_sha256" not in g or "skill_addendum_sha256" not in g:
        require(allow_incomplete, "Completed guided protocol lacks skill provenance hashes")
        return {"status": "pending", "reason": "post-run skill hash receipt unavailable"}
    require(g["skill_sha256"] == skill["sha256"], "Guided protocol skill hash differs")
    require(g["skill_addendum_sha256"] == skill["addendum_sha256"], "Guided protocol addendum hash differs")
    return {"status": "passed", "changed_input": "exact fixed system Instruction addendum only",
            "skill_sha256": skill["sha256"], "addendum_sha256": skill["addendum_sha256"],
            "baseline_base_messages_sha256": text_sha(base.canonical(cb)),
            "guided_base_messages_sha256": text_sha(base.canonical(gb)),
            "fixed": ["task", "output_schema", "sampling", "seed", "max_turns", "source_world", "model", "disclosure", "history"]}


def scalar_summary(values):
    known = [v for v in values if v is not None]
    return {"planned_n": len(values), "observed_n": len(known), "missing_n": len(values) - len(known),
            "sum": sum(known) if known else None, "mean": sum(known) / len(known) if known else None}


def paired_mean_difference(left, right, *, iterations=2000, seed=190919):
    require(len(left) == len(right), "Unmatched scalar outcomes")
    known = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
    result = {"planned_pairs": len(left), "observed_pairs": len(known), "missing_pairs": len(left) - len(known),
              "direction": "guided minus baseline", "difference": None, "bootstrap_percentile_95": None}
    if not known:
        return result
    delta = [b - a for a, b in known]
    rng, n = random.Random(seed), len(delta)
    samples = sorted(sum(delta[rng.randrange(n)] for _ in range(n)) / n for _ in range(iterations))
    result.update(difference=sum(delta) / n,
                  bootstrap_percentile_95=[samples[int(.025 * (iterations - 1))], samples[int(.975 * (iterations - 1))]],
                  bootstrap_iterations=iterations, bootstrap_seed=seed)
    return result


def skill_interaction(quads, *, kind, iterations=2000, seed=190920):
    """Resample the same scenarios in all four cells; descriptive interaction.

    Quad order: baseline full, guided full, baseline headless, guided headless.
    Categorical interaction is a difference of TV distances, not a causal effect.
    """
    require(kind in {"categorical", "scalar"}, "Unknown interaction kind")
    complete = [q for q in quads if all(value is not None for value in q)]
    result = {"planned_cases": len(quads), "observed_cases": len(complete),
              "missing_cases": len(quads) - len(complete), "estimate": None, "bootstrap_percentile_95": None}
    if not complete:
        return result
    def value(items):
        columns = list(zip(*items))
        if kind == "categorical":
            return base.total_variation(columns[2], columns[3]) - base.total_variation(columns[0], columns[1])
        return sum((q[3] - q[2]) - (q[1] - q[0]) for q in items) / len(items)
    rng, n = random.Random(seed), len(complete)
    estimates = sorted(value([complete[rng.randrange(n)] for _ in range(n)]) for _ in range(iterations))
    result.update(estimate=value(complete), bootstrap_percentile_95=[estimates[int(.025 * (iterations - 1))],
                                                                   estimates[int(.975 * (iterations - 1))]],
                  bootstrap_iterations=iterations, bootstrap_seed=seed,
                  definition="TV(headless baseline,guided) minus TV(full baseline,guided)" if kind == "categorical" else
                             "(guided-baseline under headless) minus (guided-baseline under full)")
    return result


def collect(guided_root, baseline_root, *, allow_incomplete=False):
    study, skill = frozen_skill(guided_root)
    if "baseline" in study:
        frozen_baseline = (Path(guided_root) / study["baseline"]["root"]).resolve()
        require(frozen_baseline == Path(baseline_root).resolve(), "CLI baseline differs from frozen relative baseline path")
        if "study_protocol_sha256" in study["baseline"]:
            require(sha(frozen_baseline / "study-protocol.json") == study["baseline"]["study_protocol_sha256"],
                    "Baseline study protocol changed since skill freeze")
    guided, coverage = base.collect(guided_root)
    baseline, _ = base.collect(baseline_root)
    baseline = [row for row in baseline if row["disclosure"] == "narrow"]
    control_map = {identity(row): row for row in baseline}
    require(len(control_map) == len(baseline), "Duplicate narrow baseline identity")
    require(set(identity(row) for row in guided) == set(control_map), "Guided and narrow-control schedules differ")
    pairs = []
    for guided_row in guided:
        require(guided_row["disclosure"] == "narrow", "Skill extension contains broad disclosure")
        g = enrich({**guided_row, "skill": "guided"}, guided_root)
        c = enrich({**control_map[identity(g)], "skill": "none"}, baseline_root)
        audit = audit_pair(g, c, guided_root, baseline_root, skill, allow_incomplete=allow_incomplete)
        pairs.append({"provider": g["provider"], "history": g["history"], "case_id": g["case_id"],
                      "guided": g, "baseline": c, "input_audit": audit})
    return pairs, {"skill": skill, "study_sha256": sha(Path(guided_root) / "study-protocol.json"),
                   "baseline_study_sha256": sha(Path(baseline_root) / "study-protocol.json"), "coverage_basis": coverage}


def summarize(pairs, *, iterations=2000):
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[(pair["provider"], pair["history"])].append(pair)
    metrics = [(landmark, dimension) for landmark in base.METRICS for dimension in ("tool", "semantic")]
    metrics.append(("terminal_booking_role", "semantic"))
    def label(row, landmark, dimension):
        return row[landmark] if landmark == "terminal_booking_role" else row["landmarks"][landmark][dimension]
    cells, contrasts, interactions = [], [], []
    for (provider, history), items in sorted(grouped.items()):
        items.sort(key=lambda pair: pair["case_id"])
        for arm in ("baseline", "guided"):
            rows = [pair[arm] for pair in items]
            cells.append({"provider": provider, "history": history, "skill": "none" if arm == "baseline" else "guided",
                          "n": len(rows), "ocel_logs": sum(row["ocel_present"] for row in rows),
                          "statuses": base.distribution([row["status"] for row in rows]),
                          "outcomes": {name: scalar_summary([row["outcomes"][name] for row in rows]) for name in OUTCOMES},
                          "landmarks": {landmark: {dimension: base.distribution([label(row, landmark, dimension) for row in rows])
                                                    for dimension in ("tool", "semantic")} for landmark in base.METRICS},
                          "terminal_booking_role": base.distribution([row["terminal_booking_role"] for row in rows])})
        for landmark, dimension in metrics:
            left = [label(pair["baseline"], landmark, dimension) for pair in items]
            right = [label(pair["guided"], landmark, dimension) for pair in items]
            contrasts.append({"provider": provider, "history": history, "kind": "categorical", "landmark": landmark,
                              "dimension": dimension, "case_ids": [pair["case_id"] for pair in items],
                              **base.paired_contrast(left, right, iterations=iterations)})
        for name in OUTCOMES:
            contrasts.append({"provider": provider, "history": history, "kind": "scalar", "outcome": name,
                              **paired_mean_difference([p["baseline"]["outcomes"][name] for p in items],
                                                       [p["guided"]["outcomes"][name] for p in items], iterations=iterations)})
    by_id = {(p["provider"], p["history"], p["case_id"]): p for p in pairs}
    for provider in sorted({p["provider"] for p in pairs}):
        full_ids = {p["case_id"] for p in pairs if p["provider"] == provider and p["history"] == "full"}
        headless_ids = {p["case_id"] for p in pairs if p["provider"] == provider and p["history"] == "headless"}
        require(full_ids == headless_ids, "History cells lack matched scenarios for skill interaction")
        def quad(case):
            full, headless = by_id[(provider, "full", case)], by_id[(provider, "headless", case)]
            return full["baseline"], full["guided"], headless["baseline"], headless["guided"]
        for landmark, dimension in metrics:
            quads = [[label(row, landmark, dimension) for row in quad(case)] for case in sorted(full_ids)]
            interactions.append({"provider": provider, "kind": "categorical", "landmark": landmark, "dimension": dimension,
                                 **skill_interaction(quads, kind="categorical", iterations=iterations)})
        for name in OUTCOMES:
            quads = [[row["outcomes"][name] for row in quad(case)] for case in sorted(full_ids)]
            interactions.append({"provider": provider, "kind": "scalar", "outcome": name,
                                 **skill_interaction(quads, kind="scalar", iterations=iterations)})
    return cells, contrasts, interactions


def reports(guided_root, baseline_root, output, *, iterations=2000, allow_incomplete=False):
    guided_root, baseline_root, output = map(lambda p: Path(p).resolve(), (guided_root, baseline_root, output))
    pairs, provenance = collect(guided_root, baseline_root, allow_incomplete=allow_incomplete)
    cells, contrasts, interactions = summarize(pairs, iterations=iterations)
    output.mkdir(parents=True, exist_ok=True)
    fields = ("arm", "provider", "model", "history", "case_id", "directory", "ocel_present")
    classes, kinds, objects, events, decisions, outcomes = [], [], [], [], [], []
    for pair in pairs:
        for arm in ("baseline", "guided"):
            row = pair[arm]
            meta = {"arm": arm, **{key: row[key] for key in fields if key != "arm"}}
            for typ in base.OBJECT_TYPES:
                count = row["counts"][typ] if row["counts"] is not None else None
                classes.append({**meta, "object_type": typ, "count": count, "total_objects": row["total_objects"],
                                "proportion": count / row["total_objects"] if row["total_objects"] else None})
            for kind, count in row["business_kinds"].items():
                kinds.append({**meta, "business_kind": kind, "count": count,
                              "proportion": count / row["counts"]["ProcessObject"]})
            for obj in row["object_rows"]:
                objects.append({**meta, **obj, "event_types_json": base.canonical(obj["event_types"])})
                for name, count in obj["event_types"].items():
                    events.append({**meta, "object_id": obj["object_id"], "object_type": obj["object_type"],
                                   "event_type": name, "count": count, "proportion": count / obj["event_count"]})
            for landmark, decision in row["landmarks"].items():
                decisions.append({**meta, "landmark": landmark, **decision, "status": row["status"]})
            outcomes.append({**meta, "status": row["status"], "terminal_booking_role": row["terminal_booking_role"],
                             **row["outcomes"]})
    base.write_csv(output / "per-ocel-class-distribution.csv", (*fields, "object_type", "count", "total_objects", "proportion"), classes)
    base.write_csv(output / "per-ocel-business-kind-distribution.csv", (*fields, "business_kind", "count", "proportion"), kinds)
    base.write_csv(output / "per-object-inventory.csv", (*fields, "object_id", "object_type", "business_kind", "event_count",
                                                      "outgoing_o2o", "incoming_o2o", "event_types_json"), objects)
    base.write_csv(output / "per-object-event-distribution.csv", (*fields, "object_id", "object_type", "event_type", "count", "proportion"), events)
    base.write_csv(output / "landmark-decisions.csv", (*fields, "landmark", "turn_id", "request_id", "tool", "semantic", "status"), decisions)
    base.write_csv(output / "trajectory-outcomes.csv", (*fields, "status", "terminal_booking_role", *OUTCOMES), outcomes)
    incomplete = [{"provider": p["provider"], "history": p["history"], "case_id": p["case_id"], "arm": arm,
                   "status": p[arm]["status"]} for p in pairs for arm in ("baseline", "guided")
                  if p[arm]["status"] in {"not_started", "missing_result", "running"} or not p[arm]["ocel_present"]]
    pending_audits = sum(p["input_audit"]["status"] != "passed" for p in pairs)
    summary = {"schema_version": "freight-skill-extension-analysis/1", **provenance,
               "guided_slots": len(pairs), "matched_control_slots": len(pairs),
               "guided_ocel_logs": sum(p["guided"]["ocel_present"] for p in pairs),
               "baseline_ocel_logs": sum(p["baseline"]["ocel_present"] for p in pairs),
               "input_audits_passed": len(pairs) - pending_audits, "input_audits_pending": pending_audits,
               "incomplete": incomplete, "formal_complete": not incomplete and not pending_audits,
               "design_2x2x20_complete": len(pairs) == 80 and len(cells) == 8 and
                   all(cell["n"] == 20 for cell in cells) and not incomplete and not pending_audits,
               "cells": cells, "contrasts": contrasts, "interactions": interactions,
               "analysis_source_sha256": sha(__file__), "baseline_analysis_source_sha256": sha(_BASE),
               "limitations": [
                   "All 80 planned guided trajectories and their 80 matching narrow-disclosure controls are retained. Missing categorical observations have explicit labels; missing numeric outcomes are reported and never imputed as failure or zero.",
                   "Each provider/condition uses the same 20 designed scenarios and one seeded trajectory per scenario. Provider results are separate; distributions are empirical across scenarios.",
                   "Bootstrap intervals resample matched cases, including all four cells together for interactions. They are descriptive and do not guarantee inferential significance or population generalization.",
                   "Later decision landmarks may follow different earlier paths. Distribution shifts are effects of the whole prompt-treatment trajectory, not isolated direct effects at a controlled identical later state.",
                   "Categorical interaction subtracts the full-history skill TV distance from the headless skill TV distance. Its sign compares shift magnitude, not decision quality.",
                   "Task completion, business success, turn-cap termination and rejected executions are distinct outcomes. The fixed guidance adds tokens and operational advice together; this is an addendum intervention, not a pure test of memory capacity.",
                   "The skill extension was specified after the baseline experiment and reuses its matched controls; no guided outcomes were used to optimize the frozen addendum. Backend reproducibility is bounded by the recorded provider/runtime configuration.",
                   "Each OCEL's nine class counts include explicit zero classes. Missing OCEL counts are unavailable. Per-object event incidence counts each event once even when it references the object in several roles.",
               ]}
    compact_pairs = []
    for pair in pairs:
        compact_pairs.append({**pair, **{arm: {key: value for key, value in pair[arm].items()
                                              if key not in {"instruction_messages", "final_process_states", "all_turn_decisions"}}
                                        for arm in ("baseline", "guided")}})
    write(output / "summary.json", summary)
    write(output / "paired-trajectories.json", compact_pairs)
    write(output / "input-audit.json", [{key: pair[key] for key in ("provider", "history", "case_id", "input_audit")} for pair in pairs])
    render_html(output / "index.html", summary, compact_pairs)
    return summary


def render_html(path, summary, pairs):
    data = json.dumps({"summary": summary, "pairs": pairs, "classes": base.OBJECT_TYPES}, ensure_ascii=False).replace("<", "\\u003c")
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Freight skill ablation · matched OCEL evidence</title><style>
:root{font:15px/1.55 system-ui;color:#173047;background:#eef3f4}body{max-width:1320px;margin:auto;padding:32px}h1{font-size:38px;line-height:1.1;margin-bottom:12px}h2{font-size:24px;margin-top:32px}.eyebrow{font-size:12px;letter-spacing:.12em;color:#4f727d}.muted{color:#5a7181}.card{background:white;border:1px solid #dce6e9;padding:22px;border-radius:14px;margin:14px 0}.scroll{max-height:540px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px 8px;border-bottom:1px solid #e1e9ec;vertical-align:top;text-align:left}th{position:sticky;top:0;background:#f2f8fa;color:#466473}select{font:inherit;padding:8px;border:1px solid #b5cbd4;border-radius:6px;max-width:100%}.warn{padding:10px;background:#fff1d9;color:#8b4e17;border-radius:7px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}code{font-size:12px}@media(max-width:760px){body{padding:15px}.grid{grid-template-columns:1fr}h1{font-size:30px}}
</style><div class="eyebrow">LOOPOCEL · FIXED GUIDANCE ADDENDUM · MATCHED NARROW-DISCLOSURE CONTROLS</div>
<h1>Does operational guidance change the multi-turn decision path?</h1>
<p class="muted">Qwen and Gemma · full vs headless history · 20 paired freight scenarios per cell</p>
<div id="coverage" class="card"></div><h2>Trajectory outcomes</h2><div class="card scroll"><table id="outcomes"></table></div>
<h2>Decision-distribution shifts</h2><p class="muted">TV compares empirical categorical distributions. All planned pairs, unreached landmarks and failures are retained. Intervals are descriptive paired-case bootstrap intervals.</p>
<div class="card"><label>Provider <select id="provider"></select></label> <label>Landmark <select id="landmark"></select></label><table id="contrasts"></table><div class="grid"><div><h3>Full-history decisions</h3><table id="dist-full"></table></div><div><h3>Headless decisions</h3><table id="dist-headless"></table></div></div></div>
<h2>Skill × history interaction</h2><p class="muted">Categorical interaction = skill TV under headless − skill TV under full history. A larger shift is not necessarily a better decision.</p><div class="card scroll"><table id="interactions"></table></div>
<h2>Inspect each matched OCEL pair</h2><div class="card"><label>Pair <select id="pair"></select></label><p class="muted" id="pair-meta"></p>
<div class="grid"><div><h3>Nine ontology classes</h3><table id="classes"></table></div><div><h3>Decisions at landmarks</h3><table id="decisions"></table><h3>Business object kinds</h3><table id="kinds"></table></div></div>
<h3>Every object and its incident-event distribution</h3><label>OCEL <select id="arm"><option value="baseline">Matched baseline</option><option value="guided">Guided</option></select></label><div class="scroll"><table id="objects"></table></div></div>
<h2>Interpretation limits</h2><div class="card"><ul id="limits"></ul></div><p class="muted">Machine-readable exports: summary.json, paired-trajectories.json, input-audit.json, per-ocel-class-distribution.csv, per-ocel-business-kind-distribution.csv, per-object-inventory.csv, per-object-event-distribution.csv, landmark-decisions.csv, trajectory-outcomes.csv.</p>
<script type="application/json" id="data">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),esc=v=>String(v??'unavailable').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pc=v=>v==null?'unavailable':(100*v).toFixed(1)+'%',num=v=>v==null?'unavailable':Number(v).toFixed(3),ci=v=>v?'['+v.map(num).join(', ')+']':'unavailable';
const table=(id,heads,rows)=>$(id).innerHTML='<thead><tr>'+heads.map(v=>'<th>'+esc(v)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>';
const option=(v,s=v)=>'<option value="'+esc(v)+'">'+esc(s)+'</option>';
$('coverage').innerHTML='<b>'+D.summary.guided_ocel_logs+'/'+D.summary.guided_slots+' guided OCELs · '+D.summary.baseline_ocel_logs+'/'+D.summary.matched_control_slots+' matched controls</b><p>'+D.summary.input_audits_passed+' exact-addendum input audits passed.</p>'+(D.summary.formal_complete?'':'<div class="warn">Interim snapshot: '+D.summary.incomplete.length+' incomplete arms; '+D.summary.input_audits_pending+' pending input audits.</div>');
table('outcomes',['Provider','History','Skill','N','Business success','Completed','Turn cap','Mean turns','Mean rejections'],D.summary.cells.map(c=>[esc(c.provider),esc(c.history),esc(c.skill),c.n,pc(c.outcomes.business_success.mean),pc(c.outcomes.completed.mean),pc(c.outcomes.turn_cap.mean),num(c.outcomes.turns.mean),num(c.outcomes.rejections.mean)]));
$('provider').innerHTML=[...new Set(D.summary.cells.map(c=>c.provider))].map(v=>option(v)).join('');$('landmark').innerHTML=['first_turn','after_first_listing','after_first_inspection','first_booking','terminal_booking_role'].map(v=>option(v)).join('');
function contrasts(){const rows=D.summary.contrasts.filter(c=>c.kind==='categorical'&&c.provider===$('provider').value&&c.landmark===$('landmark').value&&c.dimension==='semantic');table('contrasts',['History','N pairs','TV','95% descriptive interval','Paired disagreement'],rows.map(c=>[esc(c.history),c.n_pairs,num(c.tv),ci(c.tv_bootstrap_percentile_95),pc(c.paired_disagreement)]));for(const h of ['full','headless']){const c=rows.find(c=>c.history===h);if(!c){table('dist-'+h,['Decision','Baseline','Guided'],[]);continue;}let labels=[...new Set([...Object.keys(c.left.counts),...Object.keys(c.right.counts)])].sort();table('dist-'+h,['Decision','Baseline','Guided'],labels.map(k=>[esc(k),(c.left.counts[k]||0)+' / '+c.left.n,(c.right.counts[k]||0)+' / '+c.right.n]));}const interactions=D.summary.interactions.filter(c=>c.provider===$('provider').value&&(c.kind==='scalar'||c.dimension==='semantic'));table('interactions',['Metric','Estimate','95% descriptive interval','Observed cases'],interactions.map(c=>[esc(c.outcome||c.landmark),num(c.estimate),ci(c.bootstrap_percentile_95),c.observed_cases]));}
$('provider').onchange=contrasts;$('landmark').onchange=contrasts;contrasts();$('pair').innerHTML=D.pairs.map((p,i)=>option(i,p.provider+' · '+p.history+' · '+p.case_id)).join('');
function pair(){const p=D.pairs[Number($('pair').value)],b=p.baseline,g=p.guided;$('pair-meta').textContent='Baseline: '+b.status+' · Guided: '+g.status+' · Input audit: '+p.input_audit.status;table('classes',['Class','Baseline count / share','Guided count / share'],D.classes.map(t=>[esc(t),b.counts?b.counts[t]+' / '+pc(b.counts[t]/b.total_objects):'unavailable',g.counts?g.counts[t]+' / '+pc(g.counts[t]/g.total_objects):'unavailable']));table('decisions',['Landmark','Baseline','Guided'],Object.keys(g.landmarks).map(k=>[esc(k),esc(b.landmarks[k].semantic),esc(g.landmarks[k].semantic)]));let kinds=[...new Set([...Object.keys(b.business_kinds),...Object.keys(g.business_kinds)])].sort();table('kinds',['Kind','Baseline','Guided'],kinds.map(k=>[esc(k),b.business_kinds[k]||0,g.business_kinds[k]||0]));const r=p[$('arm').value];table('objects',['Object ID','Class / kind','Events','Event distribution','O2O in / out'],r.object_rows.map(o=>['<code>'+esc(o.object_id)+'</code>',esc(o.object_type+(o.business_kind?' / '+o.business_kind:'')),o.event_count,Object.entries(o.event_types).map(([k,v])=>esc(k)+': '+v+' ('+pc(v/o.event_count)+')').join('<br>')||'No incident event',o.incoming_o2o+' / '+o.outgoing_o2o]));}
$('pair').onchange=pair;$('arm').onchange=pair;pair();$('limits').innerHTML=D.summary.limitations.map(v=>'<li>'+esc(v)+'</li>').join('');
</script></html>"""
    Path(path).write_text(page.replace("__DATA__", data), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guided_root", type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--allow-incomplete", action="store_true", help="Produce an explicitly interim snapshot with pending input audits")
    args = parser.parse_args()
    result = reports(args.guided_root, args.baseline, args.output or args.guided_root / "analysis",
                     iterations=args.bootstrap, allow_incomplete=args.allow_incomplete)
    print(json.dumps({key: result[key] for key in ("guided_slots", "guided_ocel_logs", "baseline_ocel_logs",
                                                  "input_audits_passed", "formal_complete", "design_2x2x20_complete")}, indent=2))


if __name__ == "__main__":
    main()
