"""Frozen, paired multi-turn freight interventions using direct local providers.

The source checkpoint is an OCEL object-state package. Each trajectory is run in
a fresh worker process; the business service consumes restored OCEL state. All
emitted outputs/results remain logged even when the headless context omits them.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from loopocel import llm
from loopocel.freight_round1.run import Capture, canonical, now, write
from loopocel.freight_round1.convert import convert

MODELS = {"gemma": "gemma-4-E4B-it-QAT-Q4", "qwen": "Qwen3-4B-Instruct-2507-BF16"}
ENDPOINTS = {"gemma": "http://127.0.0.1:18083", "qwen": "http://127.0.0.1:18084"}
CONDITIONS = [{"disclosure": d, "history": h} for d in ("broad", "narrow") for h in ("full", "headless")]
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0,
            "repeat_penalty": 1.0, "max_tokens": 1024, "cache_prompt": False,
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}

SYSTEM = """You are a freight forwarder using a simulated business service.
Complete the task through tool requests, then return final. Output exactly one
JSON object {"name":"tool_name","arguments":{...}} per response using the provided
schema. Do not invent identifiers, query results, booking or customer updates.
Tools:
- list_sailings(order_id): obtain published route listings. The returned coverage
  can be incomplete. An omitted sailing is unknown, not ineligible. Published
  records have their own source version and are not a guarantee of current facts.
- inspect_sailing(vessel_id): obtain current carrier details for that one sailing.
- book_shipment(order_id, vessel_id): attempt a booking against actual route,
  preparation time, arrival deadline and remaining capacity. A rejected request
  creates no shipment; investigate another candidate or escalate as appropriate.
- get_shipment(shipment_id): retrieve the actual shipment status after booking.
- record_customer_update(shipment_id, status): store the observed status for the
  customer in this simulated service. It does not send an external message.
- escalate_order(order_id, reason): leave an unbooked task for human handling.
- final(message): finish with a concise truthful summary after the business work.
Start by surveying published sailings. Prefer the lowest price among eligible
sailings. Use current evidence when it conflicts with older information. You may
inspect any sailing in the fixed directory, including one absent from a listing.
After booking, inspect shipment status, record the customer update, then finish.
You choose the subsequent tools. A published timetable is not an actual departure
or arrival. Do not assume that an old quote or a returned receipt proves delivery.
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_hash(state):
    return hashlib.sha256(canonical(state).encode()).hexdigest()


def restore_checkpoint(path, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError("Frozen checkpoint changed")
    log = json.loads(Path(path).read_text())
    state = {}
    for obj in log["objects"]:
        if obj["type"] != "ProcessObject":
            raise ValueError("Initial world checkpoint must contain only ProcessObjects")
        if obj["id"] in state:
            raise ValueError("Duplicate checkpoint business identity")
        versions = [a for a in obj["attributes"] if a["name"] == "state"]
        if len(versions) != 1:
            raise ValueError("Initial checkpoint must have exactly one state per object")
        state[obj["id"]] = json.loads(versions[0]["value"])
    return state


def prepare(root):
    from loopocel.freight_ablation_round3.scenario import build_scenarios, task_text, tool_schema
    root = root.resolve()
    if (root / "study-protocol.json").exists():
        raise ValueError("Study is already frozen")
    root.mkdir(parents=True, exist_ok=True)
    cases = build_scenarios()
    if len(cases) != 20 or len({c["id"] for c in cases}) != 20:
        raise ValueError("The formal set must contain exactly twenty distinct cases")
    for index, case in enumerate(cases):
        directory = root / "checkpoints" / case["id"]
        checkpoint = directory / "loopocel.json"
        if checkpoint.exists():
            # A frozen checkpoint already placed here (the released archives ship them): keep it, so
            # that the case file, the per-trajectory protocols and the verifier bind the same bytes.
            # It must still hold exactly the case's initial business state.
            if state_hash(restore_checkpoint(checkpoint, sha(checkpoint))) != state_hash(case["initial_objects"]):
                raise ValueError(f"Existing checkpoint does not hold the case's initial state: {case['id']}")
        else:
            directory.mkdir(parents=True, exist_ok=False)
            cap = Capture(directory)
            cap.raw("business_initial", {"objects": case["initial_objects"]})
            for oid in case["initial_objects"]:
                cap.event("ProcessObject.Registered", subject=oid)
            convert(directory)
        spec = {k: deepcopy(v) for k, v in case.items() if k != "initial_objects"}
        spec.update(task_instruction=task_text(case), output_schema=tool_schema(case),
                    source_checkpoint={"path": str(checkpoint.relative_to(root)),
                        "sha256": sha(checkpoint), "initial_state_sha256": state_hash(case["initial_objects"])})
        write(root / "cases" / (case["id"] + ".json"), spec)
    schedule = []
    for provider, model in MODELS.items():
        rows = []
        for index, case in enumerate(cases):
            for condition in CONDITIONS:
                label = condition["disclosure"] + "-" + condition["history"]
                rows.append({"provider": provider, "model": model, "condition": condition,
                    "case_id": case["id"], "seed": 91173 + index,
                    "directory": f"trajectories/{provider}/{label}/{case['id']}"})
        random.Random(18092026).shuffle(rows)
        schedule.extend(rows)
    sources = [Path(__file__), ROOT / "src/loopocel/freight_ablation_round3/scenario.py",
               ROOT / "src/loopocel/freight_round1/run.py", ROOT / "src/loopocel/freight_round1/convert.py"]
    protocol = {"version": "freight-multiturn-context/1", "frozen_at": now(),
                "providers": list(MODELS), "models": MODELS, "conditions": CONDITIONS,
                "case_ids": [c["id"] for c in cases], "trajectories": schedule,
                "formal_trajectories": 160, "per_model_condition": 20, "max_turns": 12,
                "sampling": SAMPLING, "schedule_seed": 18092026,
                "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in sources},
                "case_hashes": {c["id"]: sha(root / "cases" / (c["id"] + ".json")) for c in cases},
                "landmarks": ["after_first_listing", "after_first_inspection", "first_booking"],
                "primary_comparisons": "Within each provider: broad vs narrow at each history, full vs headless at each disclosure. All 20 paired cases retained.",
                "scope": "Full task trajectories with a 12-turn censoring limit. Authored finite scenario set; no iid real-world generalization or pure weights comparison.",
                "freeze_rule": "Do not replace failed or null trajectories. Protocol changes require a new study version; pilot traces remain separate.",
                "legacy": "D2 state restoration, paired factors and categorical actions retained; old EOD schema and single-decision stopping retired."}
    write(root / "study-protocol.json", protocol)
    return protocol


def run(root, directory, provider, case_id, condition, seed, cohort="formal", max_turns=12, endpoint=None, model=None):
    from loopocel.freight_ablation_round3.scenario import Service
    server = llm.resolve(provider, url=endpoint, model=model, default_url=ENDPOINTS[provider], default_model=MODELS[provider])
    root, directory = root.resolve(), directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    study = json.loads((root / "study-protocol.json").read_text())
    for name, expected in study["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Frozen implementation changed: {name}")
    spec_path = root / "cases" / (case_id + ".json")
    if sha(spec_path) != study["case_hashes"][case_id]:
        raise ValueError("Frozen case changed")
    spec = json.loads(spec_path.read_text())
    checkpoint = root / spec["source_checkpoint"]["path"]
    initial = restore_checkpoint(checkpoint, spec["source_checkpoint"]["sha256"])
    if state_hash(initial) != spec["source_checkpoint"]["initial_state_sha256"]:
        raise ValueError("Restored business state differs from frozen source")
    base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": spec["task_instruction"]}]
    fmt = {"type": "json_schema", "json_schema": {"name": "freight_action", "strict": True, "schema": spec["output_schema"]}}
    protocol = {"version": study["version"], "provider": provider, "model": server.model, "endpoint": server.public(),
        "case_id": case_id, "condition": condition, "seed": seed, "max_turns": max_turns,
        "cohort": cohort, "scenario": spec, "base_messages": base, "sampling": SAMPLING,
        "source_checkpoint": {**spec["source_checkpoint"], "path": os.path.relpath(checkpoint, directory)},
        "input_boundary": "One actual HTTP model interaction is one Turn; complete request captured",
        "history_boundary": "headless omits prior Response/ActionResult history from future model inputs; all trace evidence remains logged",
        "study_protocol_sha256": sha(root / "study-protocol.json")}
    write(directory / "protocol.json", protocol)
    cap, service = Capture(directory), Service(directory, initial, spec, condition["disclosure"])
    oracle = {"turns": [], "requests": [], "executions": [], "results": [], "final_objects": {}, "events": []}
    outcome = {"status": "running", "started_at": now(), "provider": provider, "model": server.model,
               "case_id": case_id, "condition": condition, "cohort": cohort, "business_success": False}
    landmarks = {k: None for k in study["landmarks"]}
    all_messages, all_sources = [], []
    seen_listing, seen_inspection = False, False
    pending_landmarks = []
    previous = None
    cap.raw("business_initial", {"objects": deepcopy(service.objects)})
    for oid in service.objects:
        cap.event("ProcessObject.Registered", subject=oid)
    cap.raw("instruction", {"id": "instruction:base", "messages": base, "request_fields": {"response_format": fmt}})
    cap.event("Instruction.Registered", subject="instruction:base")
    try:
        identity = llm.identity(server)
        props = llm.props(server)
        write(directory / "provider-models.json", identity["listing"])
        write(directory / "provider-props.json", props)
        if not identity["passed"]:
            raise RuntimeError(f"Provider model identity mismatch: {server.model} not served")
        n_ctx = llm.context_size(props)
        for index in range(1, max_turns + 1):
            tid, pid, rid = f"turn:{index}", f"prompt:{index}", f"response:{index}"
            retain = condition["history"] == "full"
            prior = all_messages if retain else all_messages[-1:]
            messages = deepcopy(base + prior)
            history_sources = all_sources[:-1] if retain else []
            history = {"id": f"history:{index}", "sources": history_sources} if history_sources else None
            layout = ["instruction:base"] + ([history["id"]] if history else []) + all_sources[-1:]
            body = {"model": server.model, "messages": messages, "stream": False,
                    **deepcopy(SAMPLING), "seed": seed + index, "response_format": fmt}
            # Servers without llama.cpp's token-counting route record null and skip the context guard.
            count = llm.input_tokens(server, body)
            write(directory / "provider" / f"turn-{index:02d}-context.json",
                  {"prompt_tokens_preflight": count, "reserved_output": body["max_tokens"], "n_ctx": n_ctx,
                   "message_count": len(messages), "history_source_ids": history_sources,
                   "current_result_ids": all_sources[-1:]})
            llm.context_guard(count, body["max_tokens"], n_ctx)
            for label in pending_landmarks:
                landmarks[label] = tid
            pending_landmarks = []
            parameters = {k: v for k, v in body.items() if k != "messages"}
            cap.raw("turn_start", {"id": tid, "index": index, "task_id": case_id, "prompt_id": pid,
                "previous_turn": previous, "parameters": parameters, "layout": layout, "history": history, "request": body})
            if history:
                cap.event("History.Assembled", subject=history["id"], prompt=pid)
            cap.event("Turn.Started", subject=tid, prompt=pid)
            cap.event("Prompt.Submitted", subject=pid, turn=tid)
            turn = {"id": tid, "prompt_id": pid, "response_id": None, "request": body,
                    "provider_response": None, "message": None, "previous_turn": previous, "action_request_ids": []}
            oracle["turns"].append(turn)
            write(directory / "provider" / f"turn-{index:02d}-request.json", body)
            (directory / "provider" / f"turn-{index:02d}-request.raw").write_bytes(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())
            start = time.monotonic()
            try:
                response, raw = llm.chat_completion(server, body)
            except Exception:
                cap.event("Turn.Failed", subject=tid, prompt=pid)
                outcome["status"] = "provider_error"
                raise
            (directory / "provider" / f"turn-{index:02d}-response.raw").write_bytes(raw)
            choice = response["choices"][0]
            message = deepcopy(choice["message"])
            cap.raw("response", {"turn_id": tid, "id": rid, "provider": response, "message": message})
            cap.event("Response.Received", subject=rid, turn=tid)
            turn.update(response_id=rid, provider_response=response, message=message)
            try:
                if message.get("role") != "assistant" or choice["finish_reason"] != "stop":
                    raise ValueError(f"Incomplete model output: {choice['finish_reason']}")
                value = json.loads(message["content"])
                import jsonschema
                jsonschema.validate(value, spec["output_schema"])
            except Exception:
                cap.event("Turn.Failed", subject=tid, response=rid)
                outcome["status"] = "invalid_response"
                raise
            cap.event("Turn.Finished", subject=tid, response=rid)
            print(canonical({"provider": provider, "case": case_id, "condition": condition,
                "turn": index, "action": value, "seconds": round(time.monotonic() - start, 3), "input_tokens": count}), flush=True)
            all_messages.append(message)
            all_sources.append(rid)
            if value["name"] == "final":
                outcome.update(status="completed", final_message=value["arguments"].get("message"))
                break
            aid, eid, result_id = f"request:{index}", f"execution:{index}", f"result:{index}"
            action = {"id": aid, "turn_id": tid, "name": value["name"], "arguments": value["arguments"]}
            if value["name"] == "book_shipment" and landmarks["first_booking"] is None:
                landmarks["first_booking"] = tid
            targets = [v for k, v in value["arguments"].items() if k.endswith("_id") and v in service.objects]
            cap.raw("action_request", {**action, "response_id": rid, "targets": targets})
            turn["action_request_ids"].append(aid)
            oracle["requests"].append(action)
            cap.event("ActionRequest.Dispatched", subject=aid, turn=tid)
            cap.raw("execution_start", {"id": eid, "turn_id": tid, "request_id": aid})
            cap.event("Execution.Started", subject=eid, request=aid)
            data, status, acted, described, changes = service.invoke(eid, value["name"], value["arguments"])
            for change in changes:
                cap.raw("business_change", {**change, "execution_id": eid, "turn_id": tid})
                cap.event("ProcessObject.Created" if change["created"] else "ProcessObject.StateChanged", subject=change["id"], execution=eid)
            cap.raw("execution_finish", {"id": eid, "turn_id": tid, "request_id": aid, "outcome": status, "acted_on": acted})
            cap.event("Execution.Finished", subject=eid, request=aid, process_object=acted)
            feedback = {"role": "user", "content": canonical({"tool_result": {"request_id": aid, "name": value["name"], "result": data}})}
            returned = {"id": result_id, "request_id": aid, "execution_id": eid, "message": feedback, "data": data}
            cap.raw("action_result", {**returned, "turn_id": tid, "describes": described})
            cap.event("ActionResult.Received", subject=result_id, execution=eid, request=aid)
            oracle["executions"].append({"id": eid, "request_id": aid, "result_id": result_id, "outcome": status, "acted_on": acted})
            oracle["results"].append(returned)
            all_messages.append(feedback)
            all_sources.append(result_id)
            previous = tid
            if value["name"] == "list_sailings" and not seen_listing:
                seen_listing = True
                pending_landmarks.append("after_first_listing")
            if value["name"] == "inspect_sailing" and not seen_inspection:
                seen_inspection = True
                pending_landmarks.append("after_first_inspection")
        else:
            outcome["status"] = "turn_limit"
    except Exception as exc:
        if outcome["status"] == "running":
            outcome["status"] = "failed"
        outcome.update(error_type=type(exc).__name__, error=str(exc))
    finally:
        shipment = service.objects.get(spec["shipment_id"])
        customer = service.objects[spec["customer_id"]]
        notification = customer.get("last_update")
        outcome.update(finished_at=now(), turns=len(oracle["turns"]), executions=len(oracle["executions"]),
            booked_vessel_id=shipment.get("vessel_id") if shipment else None,
            business_success=bool(shipment and notification),
            initial_state_sha256=state_hash(initial),
            rejected_requests=sum(e["outcome"] != "success" for e in oracle["executions"]))
        oracle["final_objects"], oracle["events"] = deepcopy(service.objects), cap.events
        write(directory / "harness-oracle.json", oracle)
        write(directory / "decision-index.json", {"schema_version": 1, "landmarks": landmarks})
        write(directory / "run-result.json", outcome)
        convert(directory)
    return outcome


def batch(root, provider):
    root = root.resolve()
    study = json.loads((root / "study-protocol.json").read_text())
    failures = 0
    for row in study["trajectories"]:
        if row["provider"] != provider:
            continue
        directory = root / row["directory"]
        if (directory / "run-result.json").exists():
            # Resume completed attempts, including failures, without replacement.
            continue
        if directory.exists():
            raise RuntimeError(f"Incomplete prior worker needs audit before resume: {directory}")
        console = root / "logs" / (provider + "-" + row["case_id"] + "-" + row["condition"]["disclosure"] + "-" + row["condition"]["history"] + ".log")
        console.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), "worker", str(root), row["directory"],
            "--provider", provider, "--case", row["case_id"], "--disclosure", row["condition"]["disclosure"],
            "--history", row["condition"]["history"], "--seed", str(row["seed"])]
        with console.open("w") as output:
            process = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=2400)
        result_path = directory / "run-result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {"status": "worker_error"}
        print(canonical({"directory": row["directory"], "status": result["status"], "turns": result.get("turns"),
                         "business_success": result.get("business_success"), "exit_code": process.returncode}), flush=True)
        if result["status"] in ("provider_error", "worker_error", "failed"):
            failures += 1
        else:
            failures = 0
        if failures >= 2:
            raise RuntimeError("Two consecutive infrastructure failures; batch stopped without replacing attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "worker", "batch"))
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", nargs="?")
    parser.add_argument("--provider", choices=MODELS)
    parser.add_argument("--case")
    parser.add_argument("--disclosure", choices=("broad", "narrow"), default="broad")
    parser.add_argument("--history", choices=("full", "headless"), default="full")
    parser.add_argument("--seed", type=int, default=91173)
    parser.add_argument("--cohort", choices=("formal", "pilot"), default="formal")
    parser.add_argument("--endpoint", default=None, help="chat-completions server for --provider; default LOOPOCEL_ENDPOINT_<PROVIDER> or the study's loopback address")
    parser.add_argument("--model", default=None, help="model identifier the server must list; default LOOPOCEL_MODEL_<PROVIDER> or the study's model")
    args = parser.parse_args()
    if args.mode == "prepare":
        value = prepare(args.root)
        print(canonical({"formal_trajectories": value["formal_trajectories"], "frozen_at": value["frozen_at"]}))
    elif args.mode == "batch":
        batch(args.root, args.provider)
    else:
        print(canonical(run(args.root, args.root / args.directory, args.provider, args.case,
            {"disclosure": args.disclosure, "history": args.history}, args.seed, args.cohort,
            endpoint=args.endpoint, model=args.model)))
