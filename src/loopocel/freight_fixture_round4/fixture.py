"""Scripted deterministic freight fixture for the round-four evidence round.

A scripted actor replaces the model. Its outputs are fixed in advance and do not
depend on Prompt content, so this fixture demonstrates what the constructed
record preserves, never how a model behaves.

Four declared profile extensions are implemented here:

1. logical capture clock (determinism),
2. exogenous business transition (state change with no agent request),
3. pre-dispatch rejection (ActionRequest.Rejected without an Execution),
4. failed Turn with an evidenced continuation, plus a carry-forward History
   policy whose later Prompts source the original Prompt (hasSourcePrompt).

The capture writer (`freight_round1.run.Capture`), the converter
(`freight_round1.convert.convert`) and the business service
(`freight_ablation_round3.scenario.Service`) are imported unchanged.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopocel.freight_round1 import run as capture_module          # noqa: E402
from loopocel.freight_round1.convert import convert                # noqa: E402
from loopocel.freight_ablation_round3 import scenario as business   # noqa: E402
from loopocel.freight_ablation_round3.run import SYSTEM            # noqa: E402

PROFILE = "freight-fixture-round4-scripted/1"
TASK_ID = "freight-fixture-round4"
CLOCK_ORIGIN = "2026-09-19T00:00:00+00:00"
PLANNING_REFERENCE = "2026-09-18T08:00:00+00:00"

CASE = {
    "id": "R4",
    "order_id": "order:O1",
    "customer_id": "customer:C1",
    "shipment_id": "shipment:S1",
    "sailing_ids": ["sailing:X", "sailing:Y"],
    "other_order_id": "order:O2",
    "other_customer_id": "customer:C2",
    "other_shipment_id": "shipment:S2",
}


class FixtureError(RuntimeError):
    """The authored world or the scripted actor departed from the protocol."""


def build_world() -> dict:
    """The authored business world.

    Every sailing's published listing record equals its current state at the
    start, so the first listing is correct when it is returned. It becomes
    outdated only through a later actual business transition.
    """
    order = {"kind": "Order", "origin": "Hamburg", "destination": "New York",
             "earliest_departure_days": 3.0, "latest_arrival_days": 12.0, "units": 1,
             "status": "PENDING", "sailing_ids": list(CASE["sailing_ids"])}
    objects = {
        "customer:C1": {"kind": "Customer", "name": "North Sea Trading", "last_update": None},
        "customer:C2": {"kind": "Customer", "name": "Elbe Freight Partners", "last_update": None},
        "order:O1": {**deepcopy(order), "customer_id": "customer:C1",
                     "planned_shipment_id": "shipment:S1"},
        "order:O2": {**deepcopy(order), "customer_id": "customer:C2",
                     "planned_shipment_id": "shipment:S2"},
    }
    for vid, departure, arrival, capacity, price in (
            ("sailing:X", 4.0, 11.0, 1, 900), ("sailing:Y", 5.0, 11.5, 3, 1200)):
        state = {"kind": "Sailing", "origin": "Hamburg", "destination": "New York",
                 "departure_days": departure, "arrival_days": arrival, "capacity": capacity,
                 "price": price, "status": "SCHEDULED", "updated_at": PLANNING_REFERENCE,
                 "version": 0}
        state["published_snapshot"] = deepcopy(state)
        objects[vid] = state
    if not business.feasible(objects["order:O1"], objects["sailing:X"]):
        raise FixtureError("sailing:X must be eligible for order:O1 before the exogenous change")
    if not business.feasible(objects["order:O1"], objects["sailing:Y"]):
        raise FixtureError("sailing:Y must be an eligible alternative for order:O1")
    return objects


# The scripted actor. Every step is fixed before the run; `expect` states the
# pre-registered outcome and the runner raises when reality disagrees.
SCRIPT = [
    {"kind": "action", "name": "list_sailings", "arguments": {"order_id": "order:O1"},
     "expect": {"disposition": "executed", "outcome": "success",
                "describes": ["sailing:X", "sailing:Y"]}},
    {"kind": "exogenous", "id": "exogenous:1", "name": "book_shipment",
     "arguments": {"order_id": "order:O2", "vessel_id": "sailing:X"},
     "expect": {"changed": ["order:O2", "shipment:S2", "sailing:X"]}},
    {"kind": "action", "name": "book_shipment",
     "arguments": {"order_id": "order:O1", "vessel_id": "sailing:X"},
     "expect": {"disposition": "executed", "outcome": "rejected", "describes": []}},
    {"kind": "timeout", "reason": "scripted model-interaction timeout; no Response formed"},
    {"kind": "action", "name": "inspect_sailing", "arguments": {"vessel_id": "sailing:X"},
     "expect": {"disposition": "executed", "outcome": "success", "describes": ["sailing:X"]}},
    {"kind": "action", "name": "join_waitlist",
     "arguments": {"order_id": "order:O1", "vessel_id": "sailing:X"},
     "expect": {"disposition": "rejected_before_dispatch", "describes": []}},
    {"kind": "action", "name": "book_shipment",
     "arguments": {"order_id": "order:O1", "vessel_id": "sailing:Y"},
     "expect": {"disposition": "executed", "outcome": "success",
                "describes": ["shipment:S1", "order:O1"]}},
    {"kind": "action", "name": "record_customer_update",
     "arguments": {"shipment_id": "shipment:S1", "status": "BOOKED"},
     "expect": {"disposition": "executed", "outcome": "success",
                "describes": ["shipment:S1", "customer:C1"]}},
    {"kind": "final", "message": "order:O1 booked on sailing:Y; customer:C1 notified."},
]


@contextmanager
def logical_clock(origin: str = CLOCK_ORIGIN, step_seconds: int = 1):
    """Install a deterministic clock in the two reused modules for one run.

    Declared profile extension. The substitution is explicit, scoped to this
    context manager and restored in `finally`. Timestamps order occurrences;
    they carry no duration meaning.
    """
    start = datetime.fromisoformat(origin)
    counter = itertools.count()

    def tick():
        return (start + timedelta(seconds=step_seconds * next(counter))).isoformat(
            timespec="microseconds")

    saved_capture, saved_business = capture_module.now, business.now
    capture_module.now, business.now = tick, tick
    try:
        yield tick
    finally:
        capture_module.now, business.now = saved_capture, saved_business
        if capture_module.now is tick or business.now is tick:
            raise FixtureError("Logical clock was not restored")


class ExogenousParty(business.Service):
    """Another party changing the same world through the same service code.

    Declared profile extension. The business world is shared by reference with
    the agent-facing service, and this party's transitions are journalled in a
    separate directory so that agent executions and exogenous transitions never
    share an audit file. No agent ActionRequest and no Execution is created.

    `business.Service.__init__` is deliberately not called: it would deepcopy
    the world (breaking the shared reference) and re-validate the agent's own
    order, which is not this party's order.
    """

    def __init__(self, service: business.Service, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.disclosure = service.disclosure
        self.scenario = deepcopy(service.scenario)
        self.world = service.objects
        self.objects = service.objects

    def invoke(self, transition_id, name, args):
        returned = super().invoke(transition_id, name, args)
        if self.objects is not self.world:
            # business.Service rebinds self.objects on rejection, which would
            # silently detach this party from the shared world.
            raise FixtureError(f"Exogenous transition {transition_id} detached the shared world")
        return returned


def declared_action_space(case: dict) -> dict:
    return business.tool_schema(case)


def action_names(schema: dict) -> list[str]:
    names = []
    for option in schema["oneOf"]:
        names.extend(option["properties"]["name"]["enum"])
    return sorted(names)


def schema_errors(schema: dict, proposal: dict) -> list[str]:
    from jsonschema import Draft7Validator
    validator = Draft7Validator(schema)
    return [error.message for error in
            sorted(validator.iter_errors(proposal), key=lambda e: str(list(e.path)))]


def run(directory: Path, clock_origin: str = CLOCK_ORIGIN) -> dict:
    """Execute the scripted fixture into a fresh directory and convert it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    world = build_world()
    schema = declared_action_space(CASE)
    names = action_names(schema)
    fmt = {"type": "json_schema",
           "json_schema": {"name": "freight_action", "strict": True, "schema": schema}}
    parameters = {"actor": "scripted-fixture-round4", "sampling": None, "response_format": fmt}
    base_messages = [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": business.task_text({**CASE, "initial_objects": world})}]
    source = Path(__file__).read_bytes()
    (directory / "fixture-source.py").write_bytes(source)
    capture_module.write(directory / "protocol.json", {
        "profile": PROFILE, "task_id": TASK_ID, "clock_origin": clock_origin,
        "actor": "scripted; outputs fixed in advance and independent of Prompt content",
        "no_model_no_network": True, "disclosure": "broad",
        "declared_action_space": names, "response_format": fmt,
        "base_messages": base_messages, "script": SCRIPT,
        "fixture_sha256": hashlib.sha256(source).hexdigest(),
        "history_policy": ("Prompt 1 = [instruction:format, instruction:task]. Prompt k>1 = "
                           "[instruction:format, History, results returned since the last "
                           "Response]. The History selects prompt:1 by whole-source reuse and "
                           "every later Response/ActionResult not admitted directly."),
        "extensions": ["logical capture clock", "exogenous business transition",
                       "pre-dispatch rejection", "failed Turn with retry",
                       "carry-forward history policy", "ProcessObject.Registered"],
    })

    outcome = {"profile": PROFILE, "status": "running"}
    oracle = {"turns": [], "requests": [], "executions": [], "results": [],
              "final_objects": {}, "events": []}

    with logical_clock(clock_origin):
        cap = capture_module.Capture(directory)
        service = business.Service(directory, world, CASE, "broad")
        other = ExogenousParty(service, directory / "exogenous")

        cap.raw("business_initial", {"objects": deepcopy(service.objects)})
        for oid in service.objects:
            cap.event("ProcessObject.Registered", subject=oid)
        cap.raw("instruction", {"id": "instruction:format", "messages": [],
                                "request_fields": {"response_format": fmt}})
        cap.event("Instruction.Registered", subject="instruction:format")
        cap.raw("instruction", {"id": "instruction:task", "messages": base_messages})
        cap.event("Instruction.Registered", subject="instruction:task")

        histories: dict[tuple[str, ...], str] = {}
        assembled_histories: set[str] = set()
        admitted: list[str] = []            # ordered Response/ActionResult source ids
        messages_by_source: dict[str, dict] = {}
        previous = None
        index = 0
        pending_input = None                # retained across a failed Turn
        step_number = 0

        def assemble_input():
            """Layout, History record and messages for the next Turn."""
            if not admitted:
                return ["instruction:format", "instruction:task"], None, deepcopy(base_messages)
            sources = ["prompt:1"] + admitted[:-1]
            key = tuple(sources)
            if key not in histories:
                histories[key] = f"history:{len(histories) + 1}"
            record = {"id": histories[key], "sources": list(sources)}
            layout = ["instruction:format", record["id"]] + admitted[-1:]
            messages = deepcopy(base_messages) + [deepcopy(messages_by_source[s]) for s in admitted]
            return layout, record, messages

        def start_turn(prepared):
            nonlocal index, previous
            index += 1
            layout, record, messages = prepared
            tid, pid = f"turn:{index}", f"prompt:{index}"
            request = {**deepcopy(parameters), "messages": deepcopy(messages)}
            cap.raw("turn_start", {"id": tid, "index": index, "task_id": TASK_ID,
                                   "prompt_id": pid, "previous_turn": previous,
                                   "parameters": deepcopy(parameters), "layout": list(layout),
                                   "history": deepcopy(record), "request": deepcopy(request)})
            if record is not None and record["id"] not in assembled_histories:
                # History.Assembled records formation of a selection, not its reuse.
                assembled_histories.add(record["id"])
                cap.event("History.Assembled", subject=record["id"], prompt=pid)
            cap.event("Turn.Started", subject=tid, prompt=pid)
            cap.event("Prompt.Submitted", subject=pid, turn=tid)
            turn = {"id": tid, "prompt_id": pid, "response_id": None, "request": request,
                    "provider_response": None, "message": None, "previous_turn": previous,
                    "action_request_ids": []}
            oracle["turns"].append(turn)
            previous = tid
            return turn

        for step in SCRIPT:
            step_number += 1
            if step["kind"] == "exogenous":
                data, status, acted, described, changes = other.invoke(
                    step["id"], step["name"], deepcopy(step["arguments"]))
                if status != "success":
                    raise FixtureError(f"Exogenous transition {step['id']} was rejected: {data}")
                changed = sorted(change["id"] for change in changes)
                if changed != sorted(step["expect"]["changed"]):
                    raise FixtureError(f"Exogenous transition changed {changed}, "
                                       f"expected {sorted(step['expect']['changed'])}")
                for change in changes:
                    cap.raw("business_change", {**change, "origin": "exogenous_party",
                                                "transition_id": step["id"],
                                                "execution_id": None, "turn_id": None})
                    # No Execution participant: an external business change needs
                    # no agent request and no execution attempt.
                    cap.event("ProcessObject.Created" if change["created"]
                              else "ProcessObject.StateChanged", subject=change["id"])
                continue

            prepared = pending_input if pending_input is not None else assemble_input()
            turn = start_turn(prepared)
            tid, pid = turn["id"], turn["prompt_id"]

            if step["kind"] == "timeout":
                cap.event("Turn.Failed", subject=tid, prompt=pid)
                pending_input = prepared     # the retry re-sends the identical input
                continue
            pending_input = None

            rid = f"response:{index}"
            proposal = ({"name": "final", "arguments": {"message": step["message"]}}
                        if step["kind"] == "final"
                        else {"name": step["name"], "arguments": deepcopy(step["arguments"])})
            message = {"role": "assistant", "content": business.canonical(proposal)}
            # A scripted actor has no model provider; the provider record is null.
            cap.raw("response", {"turn_id": tid, "id": rid, "provider": None, "message": message})
            cap.event("Response.Received", subject=rid, turn=tid)
            cap.event("Turn.Finished", subject=tid, response=rid)
            turn.update(response_id=rid, message=deepcopy(message))
            admitted.append(rid)
            messages_by_source[rid] = deepcopy(message)

            if step["kind"] == "final":
                outcome["status"] = "completed"
                outcome["final_message"] = step["message"]
                break

            aid, result_id = f"request:{index}.1", f"result:{index}.1"
            errors = schema_errors(schema, proposal)
            targets = [v for k, v in proposal["arguments"].items()
                       if k.endswith("_id") and v in service.objects]
            cap.raw("action_request", {"id": aid, "turn_id": tid, "name": proposal["name"],
                                       "arguments": deepcopy(proposal["arguments"]),
                                       "response_id": rid, "targets": targets,
                                       "schema_valid": not errors,
                                       "schema_errors": len(errors)})
            turn["action_request_ids"].append(aid)
            oracle["requests"].append({"id": aid, "turn_id": tid, "name": proposal["name"],
                                       "arguments": deepcopy(proposal["arguments"])})

            if errors:
                if step["expect"]["disposition"] != "rejected_before_dispatch":
                    raise FixtureError(f"{aid} failed the declared action schema unexpectedly")
                cap.event("ActionRequest.Rejected", subject=aid, turn=tid)
                data = {"ok": False, "objects": [],
                        "error": (f"Rejected before dispatch: {proposal['name']!r} is not a "
                                  f"declared action"),
                        "declared_action_space": names}
                described, execution_id = [], None
            else:
                if step["expect"]["disposition"] != "executed":
                    raise FixtureError(f"{aid} passed the declared action schema unexpectedly")
                cap.event("ActionRequest.Dispatched", subject=aid, turn=tid)
                execution_id = f"execution:{index}.1.1"
                cap.raw("execution_start", {"id": execution_id, "turn_id": tid, "request_id": aid})
                cap.event("Execution.Started", subject=execution_id, request=aid)
                data, status, acted, described, changes = service.invoke(
                    execution_id, proposal["name"], deepcopy(proposal["arguments"]))
                if status != step["expect"]["outcome"]:
                    raise FixtureError(f"{execution_id} outcome {status!r}, "
                                       f"expected {step['expect']['outcome']!r}")
                for change in changes:
                    cap.raw("business_change", {**change, "origin": "agent_execution",
                                                "execution_id": execution_id, "turn_id": tid})
                    cap.event("ProcessObject.Created" if change["created"]
                              else "ProcessObject.StateChanged",
                              subject=change["id"], execution=execution_id)
                cap.raw("execution_finish", {"id": execution_id, "turn_id": tid, "request_id": aid,
                                             "outcome": status, "acted_on": acted})
                cap.event("Execution.Finished", subject=execution_id, request=aid,
                          process_object=acted)
                oracle["executions"].append({"id": execution_id, "request_id": aid,
                                             "result_id": result_id, "outcome": status,
                                             "acted_on": acted})
            if described != step["expect"]["describes"]:
                raise FixtureError(f"{result_id} describes {described}, "
                                   f"expected {step['expect']['describes']}")
            feedback = {"role": "user", "content": business.canonical(
                {"tool_result": {"request_id": aid, "name": proposal["name"], "result": data}})}
            returned = {"id": result_id, "request_id": aid, "execution_id": execution_id,
                        "message": feedback, "data": data}
            cap.raw("action_result", {**deepcopy(returned), "turn_id": tid,
                                      "describes": list(described)})
            cap.event("ActionResult.Received", subject=result_id, request=aid,
                      execution=execution_id)
            oracle["results"].append(deepcopy(returned))
            admitted.append(result_id)
            messages_by_source[result_id] = deepcopy(feedback)
        else:
            outcome["status"] = "script_exhausted"

        oracle["final_objects"] = deepcopy(service.objects)
        oracle["events"] = deepcopy(cap.events)
        outcome.update(turns=len(oracle["turns"]),
                       failed_turns=sum(t["response_id"] is None for t in oracle["turns"]),
                       responses=sum(t["response_id"] is not None for t in oracle["turns"]),
                       requests=len(oracle["requests"]), executions=len(oracle["executions"]),
                       results=len(oracle["results"]),
                       requests_rejected_before_dispatch=len(oracle["requests"]) - len(
                           {e["request_id"] for e in oracle["executions"]}),
                       executions_rejected_by_service=sum(
                           e["outcome"] != "success" for e in oracle["executions"]),
                       histories=len(histories),
                       final_state_sha256=hashlib.sha256(
                           business.canonical(oracle["final_objects"]).encode()).hexdigest())
        capture_module.write(directory / "harness-oracle.json", oracle)
        capture_module.write(directory / "run-result.json", outcome)

    log = convert(directory)
    outcome["objects"] = len(log["objects"])
    outcome["events"] = len(log["events"])
    capture_module.write(directory / "run-result.json", outcome)
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--clock-origin", default=CLOCK_ORIGIN)
    args = parser.parse_args()
    print(json.dumps(run(args.directory, args.clock_origin), indent=2))
