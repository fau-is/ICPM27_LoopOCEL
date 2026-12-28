"""Intervention analysis by re-execution on the released freight trajectories.

Recomputes, without model calls, the counts of the intervention analysis: the
results per condition (variants, order fit, repeats, optimal bookings, Turns),
the pairs of trajectories that differ in the submitted input, in the requested
operations and in three readings of the trace, the checks of the setup, the
repeated inspections with and without the earlier result in the input and
after a rejected booking, and the comparison of a trace's earlier events with
the recorded input.

Operations, outcomes, targets, booking outcomes and the results a Prompt holds
are read from each trajectory's LoopOCEL log. The saved provider requests give
the submitted input. The saved requests, responses and service records are also
used to check the reading of the log Turn by Turn; a disagreement stops the
analysis.

A trajectory directory must hold `loopocel.json`, `protocol.json`, the
`provider/` requests and responses and `service.jsonl`; the last two come from
the archive of captures.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import zip_longest
import json
from pathlib import Path
from statistics import median

SETUPS = ("gemma", "qwen")
HISTORIES = ("full", "headless")
CONDITIONS = ("broad-full", "narrow-full", "narrow-full-skill",
              "broad-headless", "narrow-headless", "narrow-headless-skill")
CODES = {"list_sailings": "L", "inspect_sailing": "I", "book_shipment": "B", "get_shipment": "G",
         "record_customer_update": "U", "escalate_order": "E", "final": "F"}
FREE_TEXT = {"F": "message", "E": "reason"}
FIT_CLASSES = ("fit_booking", "fit_escalation", "deviation", "incomplete")
FLAGS = ("input_differs", "operations_differ", "fit_differs", "repeat_in_exactly_one", "booking_differs")
RUN_FIELDS = ("setup", "condition", "scenario", "turns", "operations", "fit_class", "repeats",
              "booked_sailing", "optimal")
PAIR_FIELDS = ("setting", "setup", "scenario", "left", "right", "first_input_difference",
               "first_operation_difference", *FLAGS)


class AnalysisError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise AnalysisError(message)


def one(values, what):
    require(len(values) == 1, f"Expected exactly one {what}, found {len(values)}")
    return values[0]


# ---------------------------------------------------------------- LoopOCEL log

class Log:
    """Types, latest payloads and qualified object-to-object links of one log."""

    def __init__(self, path):
        data = json.loads(Path(path).read_bytes())
        self.type, self.payload, self.state, self.links = {}, {}, {}, defaultdict(list)
        for obj in data["objects"]:
            oid = obj["id"]
            require(oid not in self.type, f"Duplicate object {oid} in {path}")
            self.type[oid] = obj["type"]
            for name, target in (("payload", self.payload), ("state", self.state)):
                values = [a for a in obj["attributes"] if a["name"] == name]
                if values:
                    latest = max(a["time"] for a in values)
                    target[oid] = json.loads([a for a in values if a["time"] == latest][-1]["value"])
            for rel in obj["relationships"]:
                self.links[oid, rel["qualifier"]].append(rel["objectId"])

    def to(self, oid, qualifier):
        return self.links.get((oid, qualifier), [])

    def of_type(self, name):
        return [oid for oid, typ in self.type.items() if typ == name]


def decode_operation(message):
    """A response message as (code, arguments); X when it is not a well-formed operation."""
    try:
        value = json.loads(message["content"])
    except (TypeError, ValueError):
        return "X", {}
    if (not isinstance(value, dict) or value.get("name") not in CODES
            or not isinstance(value.get("arguments"), dict)):
        return "X", {}
    return CODES[value["name"]], value["arguments"]


def sailing_records(result):
    return {obj["id"]: obj for obj in result["objects"] if obj["kind"] == "Sailing"}


def read_log_turns(log, sailings, where):
    """Turns in hasNextTurn order with operation, outcome, target and held results, from the log only."""
    ordered = sorted(log.of_type("Turn"), key=lambda oid: log.payload[oid]["index"])
    require([log.payload[oid]["index"] for oid in ordered] == list(range(1, len(ordered) + 1)),
            f"Turn indices are not consecutive in {where}")
    for current, following in zip(ordered, ordered[1:] + [None]):
        require(log.to(current, "hasNextTurn") == ([following] if following else []),
                f"hasNextTurn disagrees with the Turn index at {current} in {where}")

    def source(result):
        """(operation code, described sailings, returned sailing records) of one ActionResult."""
        request = one(log.to(result, "resultOf"), f"request of {result} in {where}")
        content = json.loads(log.payload[result]["message"]["content"])["tool_result"]
        described = {oid for oid in log.to(result, "describesObject") if oid in sailings}
        return CODES[log.payload[request]["name"]], described, sailing_records(content["result"])

    def of_rejected_booking(result):
        request = one(log.to(result, "resultOf"), f"request of {result} in {where}")
        execution = one(log.to(request, "hasExecution"), f"Execution of {request} in {where}")
        return (log.payload[request]["name"], log.payload[execution]["outcome"]) == ("book_shipment", "rejected")

    turns = []
    for tid in ordered:
        prompt = one(log.to(tid, "hasPrompt"), f"Prompt of {tid} in {where}")
        response = one(log.to(tid, "hasResponse"), f"Response of {tid} in {where}")
        direct = log.to(prompt, "hasActionResult")
        carried = [r for h in log.to(prompt, "hasHistory") for r in log.to(h, "hasSourceActionResult")]
        results = list(dict.fromkeys(carried + direct))
        held = [source(r) for r in results]
        turn = {
            "listed": {s for code, described, _ in held if code == "L" for s in described},
            "inspected": {s for code, described, _ in held if code == "I" for s in described},
            "holds_rejected_booking": any(of_rejected_booking(r) for r in results),
            "direct": [source(r) for r in direct],
            "outcome": "", "target": None, "returned": {}, "described": set(),
        }
        requests = log.to(response, "hasActionRequest")
        if requests:
            request = one(requests, f"ActionRequest of {response} in {where}")
            execution = one(log.to(request, "hasExecution"), f"Execution of {request} in {where}")
            result = one(log.to(execution, "producesResult"), f"ActionResult of {execution} in {where}")
            payload = log.payload[request]
            turn["code"], turn["arguments"] = CODES[payload["name"]], payload["arguments"]
            turn["outcome"] = log.payload[execution]["outcome"]
            targets = [oid for oid in log.to(request, "targetsObject") if oid in sailings]
            if turn["code"] in ("I", "B"):
                turn["target"] = one(targets, f"targeted sailing of {request} in {where}")
            _, turn["described"], turn["returned"] = source(result)
        else:
            choice = one(log.payload[response]["provider"]["choices"], f"choice of {response} in {where}")
            turn["code"], turn["arguments"] = decode_operation(choice["message"])
            require(turn["code"] in ("F", "X"), f"{response} has an operation but no ActionRequest in {where}")
        turns.append(turn)
    return turns


# ---------------------------------------------------------------- saved requests, responses and service records

def read_saved(path, protocol):
    """Per Turn: request bytes, messages, settings and reply, checked against the protocol."""
    provider = path / "provider"
    files = sorted(provider.glob("turn-*-request.raw"))
    require(files, f"No saved requests in {provider}; unpack the archive of captures first")
    require(len(files) <= protocol["max_turns"], f"More Turns than the limit in {path}")
    saved = []
    for index, file in enumerate(files, 1):
        require(file.name == f"turn-{index:02}-request.raw", f"Request files are not consecutive in {provider}")
        body = file.read_bytes()
        request = json.loads(body)
        require(request["seed"] == protocol["seed"] + index and request["model"] == protocol["model"]
                and all(request[key] == value for key, value in protocol["sampling"].items()),
                f"Request settings differ from the protocol at Turn {index} in {path}")
        require(request["messages"][:2] == protocol["base_messages"], f"Base messages differ at Turn {index} in {path}")
        response = json.loads((provider / f"turn-{index:02}-response.raw").read_bytes())
        reply = one(response["choices"], f"choice at Turn {index} in {path}")["message"]
        settings = {key: request[key] for key in ("model", "seed", *protocol["sampling"])}
        saved.append({"body": body, "messages": request["messages"], "settings": settings, "reply": reply})
    return saved


def request_sailings(messages):
    """Sailings with a returned record in a request's messages, by the operation that returned it."""
    listed, inspected = set(), set()
    for message in messages:
        if message["role"] != "user" or not message["content"].lstrip().startswith("{"):
            continue
        tool = json.loads(message["content"])["tool_result"]
        (listed if tool["name"] == "list_sailings" else inspected if tool["name"] == "inspect_sailing"
         else set()).update(sailing_records(tool["result"]))
    return listed, inspected


def check_against_saved(turns, saved, service, where):
    """The log's operations and outcomes must equal the saved responses and service records."""
    require(len(turns) == len(saved), f"Log has {len(turns)} Turns but {len(saved)} requests are saved in {where}")
    rows = iter(service)
    for index, (turn, record) in enumerate(zip(turns, saved), 1):
        require(decode_operation(record["reply"]) == (turn["code"], turn["arguments"]),
                f"Log and saved response disagree on the operation at Turn {index} in {where}")
        if turn["code"] in ("F", "X"):
            require(index == len(turns), f"A final or invalid response is not the last Turn in {where}")
            continue
        row = next(rows, None)
        require(row is not None and row["execution_id"] == f"execution:{index}"
                and (CODES[row["name"]], row["arguments"], row["outcome"])
                == (turn["code"], turn["arguments"], turn["outcome"]),
                f"Log and service record disagree at Turn {index} in {where}")
    require(next(rows, None) is None, f"Service records without a Turn in {where}")


# ---------------------------------------------------------------- one trajectory

def order_fit(turns):
    """Class of a trajectory against the intended order.

    List sailings, then any listings, inspections or rejected bookings, then
    either an accepted booking with its confirmation, the customer update and
    the final response, or an accepted escalation and the final response.
    """
    state = "start"
    for turn in turns:
        code, accepted = turn["code"], turn["outcome"] == "success"
        if state == "start" and code == "L":
            state = "search"
        elif state == "search" and (code in ("L", "I") or (code == "B" and turn["outcome"] == "rejected")):
            continue
        elif state == "search" and code == "B" and accepted:
            state = "booked"
        elif state == "search" and code == "E" and accepted:
            state = "escalated"
        elif state == "booked" and code == "G":
            state = "confirmed"
        elif state == "confirmed" and code == "U":
            state = "updated"
        elif state == "updated" and code == "F":
            state = "fit_booking"
        elif state == "escalated" and code == "F":
            state = "fit_escalation"
        else:
            return "deviation"
    return state if state in ("fit_booking", "fit_escalation") else "incomplete"


def count_repeats(turns):
    """Repeated inspections of a sailing, with what the Prompt of the repeating Turn held."""
    counts, earlier, booking_rejected = Counter(), defaultdict(list), False
    for previous, turn in zip([None] + turns, turns):
        if turn["code"] != "I":
            booking_rejected |= (turn["code"], turn["outcome"]) == ("B", "rejected")
            continue
        target = turn["target"]
        record = turn["returned"].get(target)
        if earlier[target]:
            counts["count"] += 1
            counts["earlier_result_in_input"] += target in turn["inspected"]
            counts["directly_after_inspection"] += (previous["code"], previous["target"]) == ("I", target)
            latest = turn["direct"][-1] if turn["direct"] else None
            counts["latest_result_is_listing_of_sailing"] += bool(latest) and latest[0] == "L" and target in latest[1]
            counts["same_record_returned"] += record == earlier[target][-1]
            counts["after_rejected_booking"] += booking_rejected
            counts["rejected_booking_in_input"] += turn["holds_rejected_booking"]
        earlier[target].append(record)
    return counts


def load_trajectory(path):
    protocol = json.loads((path / "protocol.json").read_bytes())
    scenario, condition = protocol["scenario"], protocol["condition"]
    label = f"{condition['disclosure']}-{condition['history']}" + ("-skill" if condition.get("skill") else "")
    require((protocol["provider"], label, protocol["case_id"]) == path.parts[-3:],
            f"Directory and protocol disagree on setup, condition or scenario in {path}")
    sailings = set(scenario["sailing_ids"])
    log = Log(path / "loopocel.json")
    turns = read_log_turns(log, sailings, path)
    saved = read_saved(path, protocol)
    service_file = path / "service.jsonl"
    require(service_file.is_file(), f"No service records in {path}; unpack the archive of captures first")
    service = [json.loads(line) for line in service_file.read_bytes().splitlines()]
    check_against_saved(turns, saved, service, path)

    shipment = log.state.get(scenario["shipment_id"])
    booking = shipment["vessel_id"] if shipment and shipment["status"] == "BOOKED" else ""
    require(bool(booking) == (log.state[scenario["order_id"]]["status"] == "BOOKED"),
            f"Order and shipment state disagree in {path}")
    final = service[-1]["after"].get(scenario["shipment_id"]) if service else None
    require(booking == (final["vessel_id"] if final and final["status"] == "BOOKED" else ""),
            f"Log and service record disagree on the booking outcome in {path}")

    prefix, agreement = set(), Counter()
    for turn, record in zip(turns, saved):
        listed, inspected = request_sailings(record["messages"])
        turn.update(record)
        agreement["turns"] += 1
        agreement["relations_equal_request"] += (turn["listed"], turn["inspected"]) == (listed, inspected)
        agreement["prefix_equals_request"] += prefix == listed | inspected
        prefix |= turn["described"]
    return {
        "setup": protocol["provider"], "condition": label, "history": condition["history"],
        "scenario": protocol["case_id"], "turns": turns, "fit": order_fit(turns),
        "repeats": count_repeats(turns), "booking": booking,
        "optimal": booking in scenario["optimal_eligible_ids"], "agreement": agreement,
        "max_turns": protocol["max_turns"],
    }


def comparable_operation(turn):
    """Name and arguments without free text (the final message, the escalation reason)."""
    skip = FREE_TEXT.get(turn["code"])
    return turn["code"], {key: value for key, value in turn["arguments"].items() if key != skip}


def short_operation(turn):
    return turn["code"] + (":" + turn["target"][-1] if turn["target"] else "")


# ---------------------------------------------------------------- pairs

def pairings():
    """(changed setting, left condition, right condition) of every pair design."""
    for history in HISTORIES:
        yield "disclosure", f"broad-{history}", f"narrow-{history}"
        yield "skill", f"narrow-{history}", f"narrow-{history}-skill"
    for disclosure, suffix in (("broad", ""), ("narrow", ""), ("narrow", "-skill")):
        yield "history", f"{disclosure}-full{suffix}", f"{disclosure}-headless{suffix}"


def first_difference(left, right, key):
    for index, (a, b) in enumerate(zip_longest(left["turns"], right["turns"]), 1):
        if a is None or b is None or key(a) != key(b):
            return index
    return None


def make_pairs(index, scenarios):
    pairs = []
    for setting, left, right in pairings():
        for setup in SETUPS:
            for scenario in scenarios:
                a, b = index[setup, left, scenario], index[setup, right, scenario]
                first_input = first_difference(a, b, lambda turn: turn["messages"])
                first_operation = first_difference(a, b, comparable_operation)
                pairs.append({
                    "setting": setting, "setup": setup, "scenario": scenario, "left": left, "right": right,
                    "first_input_difference": first_input, "first_operation_difference": first_operation,
                    "input_differs": int(first_input is not None),
                    "operations_differ": int(first_operation is not None),
                    "fit_differs": int(a["fit"] != b["fit"]),
                    "repeat_in_exactly_one": int(bool(a["repeats"]["count"]) != bool(b["repeats"]["count"])),
                    "booking_differs": int(a["booking"] != b["booking"]),
                    "runs": (a, b),
                })
    return pairs


# ---------------------------------------------------------------- summaries

def setup_checks(runs, pairs):
    groups = {setup: defaultdict(list) for setup in SETUPS}
    for run in runs:
        for turn in run["turns"]:
            groups[run["setup"]][turn["body"]].append(turn["reply"])
    repeated = {setup: [g for g in groups[setup].values() if len(g) > 1] for setup in SETUPS}
    return {
        "pairs_with_different_model_sampling_or_seed": sum(
            any(x["settings"] != y["settings"] for x, y in zip(*(run["turns"] for run in pair["runs"])))
            for pair in pairs),
        "identical_request_groups": {setup: len(repeated[setup]) for setup in SETUPS},
        "identical_request_groups_with_different_responses": {
            setup: sum(any(reply != group[0] for reply in group[1:]) for group in repeated[setup])
            for setup in SETUPS},
        "pairs_with_operations_differing_before_inputs": sum(
            pair["operations_differ"] and (not pair["input_differs"]
                                           or pair["first_operation_difference"] < pair["first_input_difference"])
            for pair in pairs),
        "first_input_difference_turn": {
            setting: dict(sorted(Counter(str(pair["first_input_difference"]) for pair in pairs
                                         if pair["setting"] == setting).items()))
            for setting in ("history", "skill")},
    }


def condition_table(runs):
    cells = defaultdict(list)
    for run in runs:
        cells[run["setup"], run["condition"]].append(run)
    table = {}
    for setup in SETUPS:
        table[setup] = {}
        for condition in CONDITIONS:
            rows, fits = cells[setup, condition], Counter(run["fit"] for run in cells[setup, condition])
            table[setup][condition] = {
                "trajectories": len(rows),
                "variants": len({tuple(turn["code"] for turn in run["turns"]) for run in rows}),
                **{name: fits[name] for name in FIT_CLASSES},
                "with_repeat": sum(run["repeats"]["count"] > 0 for run in rows),
                "optimal": sum(run["optimal"] for run in rows),
                "median_turns": median(len(run["turns"]) for run in rows),
            }
    return table


def condition_notes(runs):
    notes = {}
    for setup in SETUPS:
        rows = [run for run in runs if run["setup"] == setup]
        narrow_full = [run for run in rows if run["condition"] == "narrow-full"]
        notes[setup] = {"narrow_full_deviations_inspecting_without_listing": sum(
            run["fit"] == "deviation" and run["turns"][0]["code"] == "I" for run in narrow_full)}
        for history in HISTORIES:
            subset = [run for run in rows if run["history"] == history]
            notes[setup][history] = {
                "trajectories": len(subset),
                "at_turn_limit_without_booking": sum(
                    len(run["turns"]) == run["max_turns"] and not run["booking"] for run in subset),
                "with_repeat": sum(run["repeats"]["count"] > 0 for run in subset),
            }
    return notes


def pair_table(pairs):
    rows = []
    for setting in ("disclosure", "history", "skill"):
        for setup in SETUPS:
            subset = [pair for pair in pairs if (pair["setting"], pair["setup"]) == (setting, setup)]
            rows.append({"setting": setting, "setup": setup, "pairs": len(subset),
                         **{flag: sum(pair[flag] for pair in subset) for flag in FLAGS}})
    return rows


def pair_notes(pairs):
    notes = {"disclosure": {}, "skill_with_full_history": {}, "history_pairs_with_repeat_only_without_history": {}}
    for setup in SETUPS:
        subset = [pair for pair in pairs if pair["setup"] == setup]
        identical = [pair for pair in subset if pair["setting"] == "disclosure" and not pair["input_differs"]]
        notes["disclosure"][setup] = {
            "identical_inputs": len(identical),
            "of_these_neither_lists": sum(
                all(turn["code"] != "L" for run in pair["runs"] for turn in run["turns"]) for pair in identical)}
        fits = [(a["fit"], b["fit"]) for pair in subset for a, b in [pair["runs"]]
                if pair["setting"] == "skill" and a["history"] == "full"]
        notes["skill_with_full_history"][setup] = {
            "deviation_to_fit": sum(a == "deviation" and b.startswith("fit") for a, b in fits),
            "fit_to_deviation": sum(a.startswith("fit") and b == "deviation" for a, b in fits)}
        notes["history_pairs_with_repeat_only_without_history"][setup] = sum(
            pair["setting"] == "history" and pair["repeat_in_exactly_one"]
            and pair["runs"][1]["repeats"]["count"] > 0 for pair in subset)
    same = [pair for pair in pairs if pair["setting"] == "disclosure" and not pair["booking_differs"]]
    notes["disclosure_pairs_with_same_booking"] = {
        "pairs": len(same),
        "change_never_in_input": sum(not pair["input_differs"] for pair in same),
        "in_input_same_operations": sum(pair["input_differs"] and not pair["operations_differ"] for pair in same),
        "operations_differ": sum(pair["operations_differ"] for pair in same),
        "no_booking_in_either": sum(not pair["runs"][0]["booking"] for pair in same),
    }
    same = [pair for pair in pairs if not pair["booking_differs"]]
    notes["all_pairs_with_same_booking"] = {
        "pairs": len(same), "fit_differs": sum(pair["fit_differs"] for pair in same),
        "repeat_in_exactly_one": sum(pair["repeat_in_exactly_one"] for pair in same)}
    return notes


def repeat_summary(runs):
    summary = {}
    for history in HISTORIES:
        total = Counter()
        per_setup = {}
        for setup in SETUPS:
            counts = sum((run["repeats"] for run in runs if (run["setup"], run["history"]) == (setup, history)),
                         Counter())
            per_setup[setup] = counts["count"]
            total += counts
        summary[history] = {"repeats": total["count"], "per_setup": per_setup,
                            **{key: total[key] for key in ("earlier_result_in_input", "directly_after_inspection",
                                                           "latest_result_is_listing_of_sailing",
                                                           "same_record_returned", "after_rejected_booking",
                                                           "rejected_booking_in_input")}}
    return summary


def input_summary(runs):
    total = sum((run["agreement"] for run in runs), Counter())
    headless = sum((run["agreement"] for run in runs if run["history"] == "headless"), Counter())
    return {"turns": total["turns"],
            "log_relations_give_the_sailing_records_of_the_request": total["relations_equal_request"],
            "headless_turns": headless["turns"],
            "headless_turns_where_earlier_events_give_them": headless["prefix_equals_request"]}


def example(index, setup="qwen", scenario="F18", disclosure="broad"):
    rows = {}
    for history in HISTORIES:
        rows[history] = [
            {"turn": k, "from_listing": sorted(s[-1] for s in turn["listed"]),
             "from_inspection": sorted(s[-1] for s in turn["inspected"]),
             "rejected_booking": turn["holds_rejected_booking"],
             "operation": short_operation(turn), "outcome": turn["outcome"]}
            for k, turn in enumerate(index[setup, f"{disclosure}-{history}", scenario]["turns"], 1)]
    return rows


def analyse(baseline, skill):
    runs = []
    for root, expected in ((baseline, CONDITIONS[0:2] + CONDITIONS[3:5]), (skill, CONDITIONS[2::3])):
        found = sorted((Path(root) / "trajectories").glob("*/*/F*"))
        require(found, f"No trajectories under {root}/trajectories")
        for path in found:
            run = load_trajectory(path)
            require(run["condition"] in expected, f"Unexpected condition {run['condition']} under {root}")
            runs.append(run)
    index = {(run["setup"], run["condition"], run["scenario"]): run for run in runs}
    scenarios = sorted({run["scenario"] for run in runs})
    require(len(index) == len(runs) == len(SETUPS) * len(CONDITIONS) * len(scenarios),
            "The trajectories do not form a complete setup x condition x scenario design")
    pairs = make_pairs(index, scenarios)
    summary = {
        "corpus": {"trajectories": len(runs), "scenarios": len(scenarios),
                   "turns": sum(len(run["turns"]) for run in runs),
                   "turn_limit": sorted({run["max_turns"] for run in runs}),
                   "temperatures": sorted({turn["settings"]["temperature"] for run in runs for turn in run["turns"]}),
                   "pairs": dict(Counter(pair["setting"] for pair in pairs))},
        "checks_of_the_setup": setup_checks(runs, pairs),
        "per_condition": condition_table(runs),
        "per_condition_notes": condition_notes(runs),
        "per_pair": pair_table(pairs),
        "per_pair_notes": pair_notes(pairs),
        "repeats": repeat_summary(runs),
        "recorded_input": input_summary(runs),
        "example": example(index),
    }
    return summary, runs, pairs


# ---------------------------------------------------------------- output

def tables(summary):
    lines = ["Results per condition (order fit: fit with booking / fit with escalation / deviation / incomplete)", "",
             "| Setup | Condition | Variants | Order fit | With repeat | Optimal | Median Turns |", "|---|---|---|---|---|---|---|"]
    for setup in SETUPS:
        for condition, cell in summary["per_condition"][setup].items():
            fit = "/".join(str(cell[name]) for name in FIT_CLASSES)
            lines.append(f"| {setup} | {condition} | {cell['variants']} | {fit} | {cell['with_repeat']} "
                         f"| {cell['optimal']} | {cell['median_turns']:g} |")
    lines += ["", "Pairs in which the two trajectories differ", "",
              "| Changed setting | Setup | Pairs | Input | Operations | Order fit | Repeats | Booking |",
              "|---|---|---|---|---|---|---|---|"]
    for row in summary["per_pair"]:
        lines.append(f"| {row['setting']} | {row['setup']} | {row['pairs']} | "
                     + " | ".join(str(row[flag]) for flag in FLAGS) + " |")
    lines += ["", "Example (sailing records in the input: from a listing; from an inspection; "
              "R: the result of a rejected booking)", "",
              "| Turn | Full history: input | operation | Headless: input | operation |", "|---|---|---|---|---|"]
    full, headless = summary["example"]["full"], summary["example"]["headless"]
    for a, b in zip_longest(full, headless):
        cells = []
        for row in (a, b):
            cells += ["", ""] if row is None else [
                f"{','.join(row['from_listing']) or '-'}; {','.join(row['from_inspection']) or '-'}"
                + ("; R" if row["rejected_booking"] else ""),
                row["operation"] + (" rejected" if row["outcome"] == "rejected" else "")]
        lines.append(f"| {(a or b)['turn']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(output, summary, runs, pairs):
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "tables.md").write_text(tables(summary), encoding="utf-8")
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RUN_FIELDS, lineterminator="\n")
        writer.writeheader()
        for run in runs:
            writer.writerow({
                "setup": run["setup"], "condition": run["condition"], "scenario": run["scenario"],
                "turns": len(run["turns"]), "operations": "|".join(short_operation(t) for t in run["turns"]),
                "fit_class": run["fit"], "repeats": run["repeats"]["count"],
                "booked_sailing": run["booking"][-1] if run["booking"] else "none", "optimal": int(run["optimal"])})
    with (output / "pairs.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PAIR_FIELDS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path, help="Study root of the context-ablation trajectories")
    parser.add_argument("--skill", required=True, type=Path, help="Study root of the guidance-extension trajectories")
    parser.add_argument("--output", type=Path, help="Directory for summary.json, tables.md, runs.csv and pairs.csv")
    args = parser.parse_args()
    summary, runs, pairs = analyse(args.baseline, args.skill)
    if args.output:
        write_outputs(args.output, summary, runs, pairs)
    print(tables(summary))


if __name__ == "__main__":
    main()
