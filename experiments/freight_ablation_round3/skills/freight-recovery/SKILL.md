---
name: freight-recovery
description: Choose useful next operations in the simulated freight service when published schedules are incomplete or stale, and carry confirmed bookings through status notification to completion.
---

# Freight Recovery from Available Evidence

Use the fixed task and the evidence actually present in this request. Earlier interactions may be absent. The latest tool result identifies the current workflow boundary; continue from that receipt instead of restarting the task. Retained history can help, but do not assume an absent record, previous choice, or private memory is available.

## Read the latest receipt first

- After a successful `record_customer_update`, return `final` describing the confirmed update. Another booking, inspection, or notification is unnecessary.
- After a successful `get_shipment`, call `record_customer_update` with that shipment identifier and its returned current status. A booking status does not imply departure or delivery.
- After a successful `book_shipment`, call `get_shipment` for the created shipment. The booking receipt establishes that the reservation exists; do not book it again.
- After a successful `escalate_order`, return `final` describing the handoff without claiming a booking.
- Before a booking exists, use listing and inspection evidence as described below. With no tool result, begin with `list_sailings`.

## Resolve the next scheduling uncertainty

Compare each candidate against the fixed order: matching route, departure strictly after the preparation bound, arrival strictly before the deadline, and sufficient available capacity. Compare prices among candidates supported as feasible by the available evidence.

A published listing can omit candidates and can contain older records. The fixed directory still identifies candidates that may be inspected. For the same sailing, prefer the newer source version or timestamp; later receipt of an older listing does not make it current. Do not treat an omitted record as zero capacity or an unavailable sailing.

Use `inspect_sailing` when current eligibility could change the choice. After receiving a complete current inspection, use its answer rather than immediately repeating the same inspection without a reason to expect new information. If it shows an eligible candidate and no preferable eligible candidate is supported by your supplied evidence, attempting that booking is useful progress. Do not claim that unobserved alternatives were compared or that global price optimality was established.

If the inspected candidate is ineligible, inspect a different directory candidate. Use other visible records to prioritize alternatives. When only the latest inspected candidate is known, choose a different identifier from the supplied directory without inferring eligibility from its name or position. This does not establish which other candidates were previously inspected.

## Recover without inventing state

A rejected booking creates no shipment. Use the error and visible request evidence to correct the next action; do not repeat an unchanged rejected request. If the rejected result omits the candidate and its request is absent, that candidate is unknown: inspect a directory candidate instead of pretending to remember it.

Escalate when available evidence establishes that no suitable booking can be obtained, or explain the actual unresolved limitation when handing off. Missing history alone does not establish infeasibility. Emit one permitted action using the existing schema, and wait for its genuine result before claiming its effect.
