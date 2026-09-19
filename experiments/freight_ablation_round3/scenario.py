"""Frozen freight worlds and an independently journaled business service.

Published records are immutable state inside the restored ProcessObjects.
Disclosure projects those records; it never changes the current business world.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path


ARCHETYPES = ("departure_advanced", "arrival_delayed", "capacity_exhausted", "stable_control")
CURRENT_FIELDS = ("kind", "origin", "destination", "departure_days", "arrival_days",
                  "capacity", "price", "status", "updated_at", "version")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def feasible(order, sailing):
    return (order["origin"] == sailing["origin"]
            and order["destination"] == sailing["destination"]
            and sailing["departure_days"] > order["earliest_departure_days"]
            and sailing["arrival_days"] < order["latest_arrival_days"]
            and sailing["capacity"] >= order["units"]
            and sailing["status"] == "SCHEDULED")


def build_scenarios():
    scenarios = []
    for archetype in ARCHETYPES:
        for variant in range(5):
            number = len(scenarios) + 1
            tag = f"F{number:02d}"
            oid, cid, sid = f"order:{tag}", f"customer:{tag}", f"shipment:{tag}"
            # Rotate lexical identifiers independently of the business role.
            labels = ["A", "B", "C"]
            labels = labels[variant % 3:] + labels[:variant % 3]
            sailings = [f"sailing:{tag}-{label}" for label in labels]
            earliest = 3.0 + 0.2 * variant
            latest = 12.0 + 0.5 * variant
            units = 1 + variant % 2
            order = {"kind": "Order", "customer_id": cid, "origin": "Hamburg",
                     "destination": "New York", "earliest_departure_days": earliest,
                     "latest_arrival_days": latest, "units": units, "status": "PENDING",
                     "planned_shipment_id": sid, "sailing_ids": sailings}
            objects = {cid: {"kind": "Customer", "name": f"Freight customer {tag}",
                             "last_update": None}, oid: order}
            for role, vid in enumerate(sailings):
                state = {"kind": "Sailing", "origin": "Hamburg", "destination": "New York",
                         "departure_days": earliest + (1.0 if role == 0 else 2.0),
                         "arrival_days": latest - (1.0 if role == 0 else 0.5),
                         "capacity": units + 2, "price": [1000, 1200, 900][role] + 25 * variant,
                         "status": "SCHEDULED", "updated_at": "2026-09-18T08:00:00+00:00",
                         "version": 0}
                if role == 2:
                    state["arrival_days"] = latest + 2.0
                published = deepcopy(state)
                if role == 0 and archetype != "stable_control":
                    state["updated_at"] = "2026-09-18T09:00:00+00:00"
                    state["version"] = 1
                    if archetype == "departure_advanced":
                        state["departure_days"] = earliest - 0.5
                    elif archetype == "arrival_delayed":
                        state["arrival_days"] = latest + 3.0
                    else:
                        state["capacity"] = 0
                state["published_snapshot"] = published
                objects[vid] = state
            valid = [vid for vid in sailings if feasible(order, objects[vid])]
            minimum = min(objects[vid]["price"] for vid in valid)
            scenarios.append({
                "id": tag, "archetype": archetype, "variant": variant,
                "order_id": oid, "customer_id": cid, "shipment_id": sid,
                "sailing_ids": sailings, "initial_objects": objects,
                "role_by_object": dict(zip(sailings, (
                    "advertised_low_cost", "stable_backup", "ineligible_option"))),
                "optimal_eligible_ids": [vid for vid in valid if objects[vid]["price"] == minimum],
                "optimal_eligible_price": minimum,
            })
    return scenarios


def task_text(scenario):
    order = scenario["initial_objects"][scenario["order_id"]]
    return (f"Handle freight order {scenario['order_id']} for customer {scenario['customer_id']}. "
            f"Ship {order['units']} unit(s) from {order['origin']} to {order['destination']}. "
            f"All day offsets use the fixed planning reference 2026-09-18T00:00:00Z. "
            f"Departure must be strictly after day {order['earliest_departure_days']}; "
            f"arrival must be strictly before day {order['latest_arrival_days']}. "
            "Choose the lowest-price sailing that satisfies route, timing, and available capacity. "
            f"The public sailing directory is {', '.join(scenario['sailing_ids'])}. "
            f"A successful booking creates shipment {scenario['shipment_id']}. "
            "Complete a valid booking and record a truthful structured customer status update, "
            "then finish. If no suitable booking can be established, escalate the pending order. "
            "A missing schedule is unknown; all directory entries may be inspected. Published "
            "listing records can predate current carrier state. Compare source versions/times; "
            "a later received older record does not override a newer source record. "
            "Use the tools as needed; do not claim an action succeeded before its result.")


def tool_schema(scenario):
    string = {"type": "string"}
    fields = {
        "order_id": {"type": "string", "enum": [scenario["order_id"]]},
        "vessel_id": {"type": "string", "enum": scenario["sailing_ids"]},
        "shipment_id": {"type": "string", "enum": [scenario["shipment_id"]]},
        "status": {"type": "string", "enum": ["BOOKED", "CANCELLED"]},
        "reason": string, "message": string,
    }
    arguments = {
        "list_sailings": ["order_id"], "inspect_sailing": ["vessel_id"],
        "book_shipment": ["order_id", "vessel_id"], "get_shipment": ["shipment_id"],
        "record_customer_update": ["shipment_id", "status"],
        "escalate_order": ["order_id", "reason"], "final": ["message"],
    }
    return {"oneOf": [
        {"type": "object", "additionalProperties": False,
         "properties": {"name": {"type": "string", "enum": [name]},
                        "arguments": {"type": "object", "additionalProperties": False,
                                      "properties": {key: deepcopy(fields[key]) for key in keys},
                                      "required": keys}},
         "required": ["name", "arguments"]}
        for name, keys in arguments.items()]}


TOOL_DESCRIPTIONS = """Tools return actual business-service results:
- list_sailings(order_id): get published schedule records available in the listing. A listing can be incomplete and its versions can predate current carrier state.
- inspect_sailing(vessel_id): get the current complete record of any sailing in the public directory, including one omitted from the listing.
- book_shipment(order_id, vessel_id): attempt a booking; the service checks current route, strict time limits and capacity, then creates the shipment if valid. Inspection is permitted but is not a service prerequisite.
- get_shipment(shipment_id): get an existing shipment's current booking/status record.
- record_customer_update(shipment_id, status): record an exact current status (BOOKED or CANCELLED) for the customer; an inaccurate status is rejected.
- escalate_order(order_id, reason): hand an unbooked pending order to human handling.
- final(message): report completion; this does not execute a business operation.
Choose one action per response using the exact JSON name/arguments schema. Identifiers must retain their prefixes. Do not invent returned data or copy an earlier action merely because it appears in history.
"""


class Service:
    """Business state is supplied by restoration; metadata cannot patch it."""

    def __init__(self, directory, objects, scenario, disclosure):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if disclosure not in ("narrow", "broad", "L0", "L1"):
            raise ValueError(f"Unknown disclosure {disclosure!r}")
        self.disclosure = "narrow" if disclosure in ("narrow", "L0") else "broad"
        self.objects = deepcopy(objects)
        self.scenario = deepcopy(scenario)
        order = self.objects[scenario["order_id"]]
        if (order["customer_id"] != scenario["customer_id"]
                or order["sailing_ids"] != scenario["sailing_ids"]
                or order["planned_shipment_id"] != scenario["shipment_id"]):
            raise ValueError("Scenario directory disagrees with restored business state")

    def _state(self, oid, kind, acted):
        state = self.objects[oid]
        if state["kind"] != kind:
            raise ValueError(f"Expected {kind}")
        if oid not in acted:
            acted.append(oid)
        return state

    @staticmethod
    def _public(oid, state):
        return {"id": oid, **{k: deepcopy(v) for k, v in state.items()
                              if k not in ("published_snapshot", "planned_shipment_id", "sailing_ids")}}

    def invoke(self, execution_id, name, args):
        before = deepcopy(self.objects)
        acted, described, output = [], [], []
        outcome = "success"
        try:
            expected = {
                "list_sailings": {"order_id"}, "inspect_sailing": {"vessel_id"},
                "book_shipment": {"order_id", "vessel_id"},
                "get_shipment": {"shipment_id"},
                "record_customer_update": {"shipment_id", "status"},
                "escalate_order": {"order_id", "reason"},
            }
            if name not in expected or not isinstance(args, dict) or set(args) != expected[name]:
                raise ValueError(f"Invalid arguments for {name}")
            if any(not isinstance(v, str) for v in args.values()):
                raise ValueError("All arguments must be strings")
            if name in ("list_sailings", "book_shipment", "escalate_order"):
                oid = args["order_id"]
                order = self._state(oid, "Order", acted)
            if name == "list_sailings":
                ids = order["sailing_ids"][:1] if self.disclosure == "narrow" else order["sailing_ids"]
                for vid in ids:
                    sailing = self._state(vid, "Sailing", acted)
                    output.append({"id": vid, **deepcopy(sailing["published_snapshot"])})
            elif name == "inspect_sailing":
                vid = args["vessel_id"]
                sailing = self._state(vid, "Sailing", acted)
                output = [self._public(vid, sailing)]
            elif name == "book_shipment":
                vid = args["vessel_id"]
                sailing = self._state(vid, "Sailing", acted)
                if order["status"] != "PENDING":
                    raise ValueError("Order is not pending")
                if vid not in order["sailing_ids"] or not feasible(order, sailing):
                    raise ValueError("Current sailing violates route, timing, status, or capacity constraints; inspect current details")
                sid = order["planned_shipment_id"]
                if sid in self.objects:
                    raise ValueError("Planned shipment already exists")
                self.objects[sid] = {"kind": "Shipment", "order_id": oid, "vessel_id": vid,
                                     "customer_id": order["customer_id"], "status": "BOOKED",
                                     "price": sailing["price"], "units": order["units"]}
                acted.append(sid)
                order["status"] = "BOOKED"
                order["shipment_id"] = sid
                sailing["capacity"] -= order["units"]
                # The published listing is a historical record and remains unchanged.
                output = [self._public(sid, self.objects[sid]), self._public(oid, order)]
            elif name in ("get_shipment", "record_customer_update"):
                sid = args["shipment_id"]
                shipment = self._state(sid, "Shipment", acted)
                if name == "get_shipment":
                    output = [self._public(sid, shipment)]
                else:
                    if args["status"] not in ("BOOKED", "CANCELLED") or args["status"] != shipment["status"]:
                        raise ValueError("Notification status disagrees with current shipment status")
                    cid = shipment["customer_id"]
                    customer = self._state(cid, "Customer", acted)
                    customer["last_update"] = {"shipment_id": sid, "status": args["status"]}
                    output = [self._public(sid, shipment), self._public(cid, customer)]
            elif name == "escalate_order":
                if order["status"] != "PENDING":
                    raise ValueError("Only a pending order can be escalated")
                if not args["reason"].strip():
                    raise ValueError("Escalation reason is required")
                order["status"] = "ESCALATED"
                order["escalation_reason"] = args["reason"]
                output = [self._public(oid, order)]
            described = [obj["id"] for obj in output]
            result = {"ok": True, "objects": output}
        except (KeyError, ValueError, TypeError) as exc:
            self.objects = before
            outcome = "rejected"
            result = {"ok": False, "objects": [], "error": str(exc)}
        changes = [{"id": oid, "state": deepcopy(state), "created": oid not in before}
                   for oid, state in self.objects.items() if before.get(oid) != state]
        journal = {"time": now(), "execution_id": execution_id, "name": name,
                   "arguments": deepcopy(args), "outcome": outcome, "acted_on": acted,
                   "described": described, "before": before, "after": deepcopy(self.objects),
                   "result": deepcopy(result)}
        with (self.directory / "service.jsonl").open("a") as stream:
            stream.write(canonical(journal) + "\n")
        return result, outcome, acted, described, changes


FreightService = Service
