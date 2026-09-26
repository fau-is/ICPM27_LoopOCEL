"""One real Gemma freight task; raw capture is independent of OCEL export."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from loopocel import llm  # noqa: E402


MODEL = "gemma-4-E4B-it-QAT-Q4"
DEFAULT_ENDPOINT = "http://127.0.0.1:18082"
FIELDS = {
    "order_id": {"type": "string", "enum": ["order:O1"]},
    "vessel_id": {"type": "string", "enum": ["vessel:VA", "vessel:VB", "vessel:VC"]},
    "shipment_id": {"type": "string", "enum": ["shipment:S1"]},
    "message": {"type": "string"},
}
ARGUMENTS = {"get_order": ["order_id"], "list_vessels": ["order_id"],
             "book_shipment": ["order_id", "vessel_id"], "get_shipment": ["shipment_id"],
             "record_customer_update": ["shipment_id", "message"], "final": ["message"]}
SCHEMA = {"oneOf": [
    {"type": "object", "additionalProperties": False,
     "properties": {"name": {"type": "string", "enum": [name]},
                    "arguments": {"type": "object", "additionalProperties": False,
                                  "properties": {k: FIELDS[k] for k in keys}, "required": keys}},
     "required": ["name", "arguments"]}
    for name, keys in ARGUMENTS.items()]}
SYSTEM = """You are a freight forwarder operating a simulated business service.
Complete the customer's booking and status communication using the tools below.
Choose one tool request per response, or final when the task is complete. Return
only {"name":"tool_name","arguments":{...}}. Choose the name first and then its
arguments. A customer update is {"name":"record_customer_update","arguments":
{"shipment_id":"shipment:S1","message":"your truthful update"}}. After the update
is confirmed, finish with {"name":"final","arguments":{"message":"your summary"}}.
There is no top-level message field. Tool descriptions:
- get_order(order_id): retrieve the order requirements and its customer.
- list_vessels(order_id): retrieve available sailings for the order route.
- book_shipment(order_id, vessel_id): book one shipment; requires departure_days
  strictly greater than earliest_departure_days and arrival_days strictly less
  than latest_arrival_days, enough capacity and a pending order.
- get_shipment(shipment_id): retrieve the current shipment and sailing status.
- record_customer_update(shipment_id, message): store a customer notification in
  this simulated system. Report the observed current status accurately.
Read requirements and sailings before booking. After booking inspect shipment
status, record a customer update, then finish. Do not invent tool results, IDs,
business success or carrier status. Prior messages and tool results remain in
the conversation without summarization; reuse their information as needed.
Identifiers include their prefixes: order:O1, vessel:VA, vessel:VB, vessel:VC,
and shipment:S1. Use these exact strings; never drop the prefix.
"""


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


class Capture:
    def __init__(self, directory):
        self.directory = directory
        self.events = []
        self.sequence = 0

    def raw(self, kind, data):
        stamp = now()
        with (self.directory / "capture.jsonl").open("a") as f:
            f.write(canonical({"kind": kind, "time": stamp, "data": data}) + "\n")
        return stamp

    def event(self, kind, **participants):
        self.sequence += 1
        relations = [{"objectId": oid, "qualifier": role}
                     for role, ids in participants.items()
                     for oid in (ids if isinstance(ids, list) else [ids]) if oid is not None]
        data = {"id": f"event:{self.sequence}", "type": kind, "relationships": relations}
        stamp = self.raw("event", data)
        self.events.append({**data, "time": stamp})


class FreightService:
    """Business transitions and their own audit journal; no OCEL dependency."""
    def __init__(self, directory):
        self.directory = directory
        self.objects = {
            "customer:C1": {"kind": "Customer", "name": "North Sea Trading", "last_update": None},
            "order:O1": {"kind": "Order", "customer_id": "customer:C1", "origin": "Hamburg",
                         "destination": "New York", "earliest_departure_days": 3,
                         "latest_arrival_days": 12, "units": 1, "status": "PENDING"},
            "vessel:VA": {"kind": "Vessel", "origin": "Hamburg", "destination": "New York",
                          "departure_days": 2, "arrival_days": 9, "capacity": 5, "status": "SCHEDULED"},
            "vessel:VB": {"kind": "Vessel", "origin": "Hamburg", "destination": "New York",
                          "departure_days": 4, "arrival_days": 11, "capacity": 2, "status": "SCHEDULED"},
            "vessel:VC": {"kind": "Vessel", "origin": "Hamburg", "destination": "New York",
                          "departure_days": 5, "arrival_days": 14, "capacity": 5, "status": "SCHEDULED"},
        }

    def invoke(self, execution_id, name, args):
        before = deepcopy(self.objects)
        acted = []
        described = []
        outcome = "success"
        try:
            expected = {
                "get_order": {"order_id"}, "list_vessels": {"order_id"},
                "book_shipment": {"order_id", "vessel_id"},
                "get_shipment": {"shipment_id"},
                "record_customer_update": {"shipment_id", "message"},
            }
            if name not in expected or set(args) != expected[name]:
                raise ValueError(f"Invalid fields for {name}; expected {sorted(expected.get(name, []))}, got {sorted(args)}")
            if any(not isinstance(v, str) for v in args.values()):
                raise ValueError("Arguments must be strings")
            if name in ("get_order", "list_vessels", "book_shipment"):
                oid = args["order_id"]
                order = self.objects[oid]
                if order["kind"] != "Order":
                    raise ValueError("Expected Order")
                acted.append(oid)
            if name == "get_order":
                described = [oid, order["customer_id"]]
                acted.append(order["customer_id"])
            elif name == "list_vessels":
                described = [k for k, v in self.objects.items() if v["kind"] == "Vessel"
                             and v["origin"] == order["origin"] and v["destination"] == order["destination"]]
                acted += described
            elif name == "book_shipment":
                vid = args["vessel_id"]
                vessel = self.objects[vid]
                acted.append(vid)
                if vessel["kind"] != "Vessel" or order["status"] != "PENDING":
                    raise ValueError("Expected an available sailing and pending order")
                if not (vessel["origin"] == order["origin"] and vessel["destination"] == order["destination"]
                        and vessel["departure_days"] > order["earliest_departure_days"]
                        and vessel["arrival_days"] < order["latest_arrival_days"]
                        and vessel["capacity"] >= order["units"]):
                    raise ValueError("Sailing violates route, timing or capacity constraints")
                sid = "shipment:S1"
                self.objects[sid] = {"kind": "Shipment", "order_id": oid, "vessel_id": vid,
                                     "customer_id": order["customer_id"], "status": "BOOKED"}
                order["status"] = "BOOKED"
                order["shipment_id"] = sid
                vessel["capacity"] -= order["units"]
                acted.append(sid)
                described = [sid, oid, vid]
            elif name in ("get_shipment", "record_customer_update"):
                sid = args["shipment_id"]
                shipment = self.objects[sid]
                if shipment["kind"] != "Shipment":
                    raise ValueError("Expected Shipment")
                acted.append(sid)
                if name == "get_shipment":
                    described = [sid, shipment["vessel_id"]]
                    acted.append(shipment["vessel_id"])
                else:
                    cid = shipment["customer_id"]
                    acted.append(cid)
                    self.objects[cid]["last_update"] = {"shipment_id": sid, "message": args["message"]}
                    described = [cid, sid]
            result = {"ok": True, "objects": [{"id": k, **deepcopy(self.objects[k])} for k in described]}
        except (KeyError, ValueError) as exc:
            outcome = "rejected"
            result = {"ok": False, "error": str(exc)}
        changes = [{"id": oid, "state": deepcopy(state), "created": oid not in before}
                   for oid, state in self.objects.items() if before.get(oid) != state]
        journal = {"time": now(), "execution_id": execution_id, "name": name,
                   "arguments": args, "outcome": outcome, "acted_on": acted,
                   "before": before, "after": deepcopy(self.objects), "result": result}
        with (self.directory / "service.jsonl").open("a") as f:
            f.write(canonical(journal) + "\n")
        return result, outcome, acted, described, changes


def run(directory, endpoint=None, max_turns=10, model=None):
    provider = llm.resolve("gemma", url=endpoint, model=model, default_url=DEFAULT_ENDPOINT, default_model=MODEL)
    directory.mkdir(parents=True, exist_ok=False)
    cap, service = Capture(directory), FreightService(directory)
    oracle = {"turns": [], "requests": [], "executions": [], "results": [],
              "final_objects": {}, "events": []}
    result = {"status": "running", "started_at": now(), "model": provider.model, "endpoint": provider.public(),
              "no_ablation": True, "history": "append-only; no compression", "max_turns": max_turns}
    source = Path(__file__).read_bytes()
    (directory / "harness-source.py").write_bytes(source)
    write(directory / "protocol.json", {**result, "task": "book and report freight status",
          "schema": SCHEMA, "system": SYSTEM, "capture_version": "freight-reference-loop/1",
          "harness_sha256": hashlib.sha256(source).hexdigest(), "development_revision": 4,
          "target": "nine-class ontology, sixteen relations; object-family events; EOD retired"})
    try:
        identity = llm.identity(provider)
        props = llm.props(provider)
        write(directory / "provider-models.json", identity["listing"])
        write(directory / "provider-props.json", props)
        if not identity["passed"]:
            raise RuntimeError(f"The selected model is not served: {provider.model}")
        n_ctx = llm.context_size(props)
        base = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Handle freight order order:O1. Book an eligible sailing, inspect its shipment status, and record a truthful update for the customer. Then report completion."}]
        messages = deepcopy(base)
        source_ids = []
        previous = None
        cap.raw("business_initial", {"objects": deepcopy(service.objects)})
        format_requirement = {"type": "json_schema", "json_schema": {
            "name": "freight_action", "strict": True, "schema": SCHEMA}}
        cap.raw("instruction", {"id": "instruction:base", "messages": base,
                                "request_fields": {"response_format": format_requirement}})
        cap.event("Instruction.Registered", subject="instruction:base")
        for index in range(1, max_turns + 1):
            tid, pid, rid = f"turn:{index}", f"prompt:{index}", f"response:{index}"
            history_sources = source_ids[:-1] if source_ids else []
            history = {"id": f"history:{index}", "sources": history_sources} if history_sources else None
            layout = ["instruction:base"] + ([history["id"]] if history else []) + (source_ids[-1:] if source_ids else [])
            body = {"model": provider.model, "messages": deepcopy(messages), "stream": False,
                    "temperature": 0.0, "top_p": 1.0, "top_k": 1, "min_p": 0,
                    "repeat_penalty": 1.0, "seed": 42, "max_tokens": 1536,
                    "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False},
                    "reasoning_effort": "none", "response_format": {"type": "json_schema",
                        "json_schema": {"name": "freight_action", "strict": True, "schema": SCHEMA}}}
            # Check the exact server-rendered context before every call. Never truncate history.
            # Servers without llama.cpp's template and tokenizer routes record null and skip the guard.
            rendered = llm.render_prompt(provider, body["messages"], body["chat_template_kwargs"])
            tokens = None if rendered is None else llm.tokenize(provider, rendered)
            count = None if tokens is None else len(tokens)
            llm.context_guard(count, body["max_tokens"], n_ctx)
            write(directory / "provider" / f"turn-{index:02d}-context.json",
                  {"rendered_prompt_sha256": None if rendered is None else hashlib.sha256(rendered.encode()).hexdigest(),
                   "prompt_tokens_preflight": count, "reserved_output": body["max_tokens"], "n_ctx": n_ctx,
                   "message_count": len(messages), "history_source_ids": source_ids})
            parameters = {k: v for k, v in body.items() if k != "messages"}
            cap.raw("turn_start", {"id": tid, "index": index, "task_id": "freight-task-1", "prompt_id": pid,
                    "previous_turn": previous, "parameters": parameters, "layout": layout,
                    "history": history, "request": body})
            if history:
                cap.event("History.Assembled", subject=history["id"], prompt=pid)
            cap.event("Turn.Started", subject=tid, prompt=pid)
            cap.event("Prompt.Submitted", subject=pid, turn=tid)
            write(directory / "provider" / f"turn-{index:02d}-request.json", body)
            (directory / "provider" / f"turn-{index:02d}-request.raw").write_bytes(
                json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())
            start = time.monotonic()
            turn = {"id": tid, "prompt_id": pid, "response_id": None, "request": body,
                    "provider_response": None, "message": None, "previous_turn": previous,
                    "action_request_ids": []}
            oracle["turns"].append(turn)
            try:
                response, raw = llm.chat_completion(provider, body)
            except Exception:
                cap.event("Turn.Failed", subject=tid, prompt=pid)
                raise
            (directory / "provider" / f"turn-{index:02d}-response.raw").write_bytes(raw)
            choice = response["choices"][0]
            message = deepcopy(choice["message"])
            if message.get("role") != "assistant" or choice["finish_reason"] != "stop":
                cap.event("Turn.Failed", subject=tid, prompt=pid)
                raise RuntimeError(f"Incomplete model response: {choice['finish_reason']}")
            cap.raw("response", {"turn_id": tid, "id": rid, "provider": response, "message": message})
            cap.event("Response.Received", subject=rid, turn=tid)
            cap.event("Turn.Finished", subject=tid, response=rid)
            turn.update(response_id=rid, provider_response=response, message=message)
            messages.append(message)
            source_ids.append(rid)
            value = json.loads(message["content"])
            import jsonschema
            jsonschema.validate(value, SCHEMA)
            is_final = value["name"] == "final"
            print(canonical({"turn": index, "kind": "final" if is_final else "tool", "name": value["name"],
                             "arguments": value["arguments"], "prompt_tokens": count,
                             "seconds": round(time.monotonic() - start, 3)}), flush=True)
            if is_final:
                result.update(status="completed", final_message=value["arguments"]["message"])
                break
            aid, eid, result_id = f"request:{index}", f"execution:{index}", f"result:{index}"
            action = {"id": aid, "turn_id": tid, "name": value["name"], "arguments": value["arguments"]}
            targets = [v for k, v in value["arguments"].items() if k.endswith("_id") and v in service.objects]
            cap.raw("action_request", {**action, "response_id": rid, "targets": targets})
            turn["action_request_ids"].append(aid)
            oracle["requests"].append(action)
            cap.event("ActionRequest.Dispatched", subject=aid, turn=tid)
            cap.raw("execution_start", {"id": eid, "turn_id": tid, "request_id": aid})
            cap.event("Execution.Started", subject=eid, request=aid)
            data, outcome, acted, described, changes = service.invoke(eid, value["name"], value["arguments"])
            for change in changes:
                cap.raw("business_change", {**change, "execution_id": eid, "turn_id": tid})
                cap.event("ProcessObject.Created" if change["created"] else "ProcessObject.StateChanged",
                          subject=change["id"], execution=eid)
            cap.raw("execution_finish", {"id": eid, "turn_id": tid, "request_id": aid,
                    "outcome": outcome, "acted_on": acted})
            cap.event("Execution.Finished", subject=eid, request=aid, process_object=acted)
            feedback = {"role": "user", "content": canonical({"tool_result": {
                "request_id": aid, "name": value["name"], "result": data}})}
            returned = {"id": result_id, "request_id": aid, "execution_id": eid,
                        "message": feedback, "data": data}
            cap.raw("action_result", {**returned, "turn_id": tid, "describes": described})
            cap.event("ActionResult.Received", subject=result_id, execution=eid, request=aid)
            oracle["executions"].append({"id": eid, "request_id": aid, "result_id": result_id,
                                         "outcome": outcome, "acted_on": acted})
            oracle["results"].append(returned)
            messages.append(feedback)
            source_ids.append(result_id)
            previous = tid
        else:
            result["status"] = "turn_limit"
        shipment = service.objects.get("shipment:S1")
        result["business_success"] = bool(shipment and shipment["vessel_id"] == "vessel:VB"
            and service.objects["customer:C1"]["last_update"] is not None)
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        result["turns"] = len(oracle["turns"])
        result["completed_turns"] = sum(t["response_id"] is not None for t in oracle["turns"])
        result["executions"] = len(oracle["executions"])
        result["finished_at"] = now()
        oracle["final_objects"] = deepcopy(service.objects)
        oracle["events"] = cap.events
        write(directory / "harness-oracle.json", oracle)
        write(directory / "run-result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default=None,
                        help=f"chat-completions server; default LOOPOCEL_ENDPOINT_GEMMA or {DEFAULT_ENDPOINT}")
    parser.add_argument("--model", default=None, help=f"model identifier; default LOOPOCEL_MODEL_GEMMA or {MODEL}")
    parser.add_argument("--max-turns", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.endpoint, args.max_turns, args.model), indent=2))
