/* Offline LoopOCEL projection UI. The source graph remains authoritative. */
(function (root) {
  "use strict";

  const CLASSES = ["Turn", "Prompt", "Response", "Instruction", "History", "ActionRequest", "Execution", "ActionResult", "ProcessObject"];
  const PRESETS = {
    response: ["Response"],
    "prompt-response": ["Prompt", "Response"],
    "prompt-response-process": ["Prompt", "Response", "ProcessObject"]
  };
  const PIN_KEYS = ["object_ids", "object_types", "event_ids", "event_types"];
  const PIN_KEY = {object_id: "object_ids", object_type: "object_types", event_id: "event_ids", event_type: "event_types"};
  const arrays = value => Array.isArray(value) ? value : [];

  function matchesTurn(log, turn, query) {
    const objects = new Set(arrays(turn.active_object_ids));
    if (query.include_history) arrays(turn.history_object_ids).forEach(id => objects.add(id));
    const events = new Set(arrays(turn.event_ids));
    const objectTypes = new Set(Array.from(objects, id => log.objects[id]?.type));
    const eventTypes = new Set(Array.from(events, id => log.events[id]?.type));
    const tests = [
      ...arrays(query.object_ids).map(id => objects.has(id)),
      ...arrays(query.object_types).map(type => objectTypes.has(type)),
      ...arrays(query.event_ids).map(id => events.has(id)),
      ...arrays(query.event_types).map(type => eventTypes.has(type))
    ];
    return !tests.length || (query.match === "all" ? tests.every(Boolean) : tests.some(Boolean));
  }

  function selectTurns(log, query) {
    return arrays(log.turns).map(turn => ({turn, matched: matchesTurn(log, turn, query)}))
      .filter(row => query.context || row.matched);
  }

  function visibleProcessObjects(turn, query) {
    return arrays(turn.process_objects).filter(object => query.include_history || arrays(object.roles).some(role => role !== "history") || arrays(object.change_event_ids).length);
  }

  function gapBefore(log, previous, current) {
    const position = log.turns.indexOf(current);
    const previousPosition = previous ? log.turns.indexOf(previous) : -1;
    const hidden = Math.max(0, position - previousPosition - 1);
    return {hidden, recorded_next: !!previous && arrays(previous.next_ids).includes(current.id)};
  }

  function exportSelection(log, query) {
    const rows = selectTurns(log, query);
    const classes = query.preset === "custom" ? arrays(query.classes) : PRESETS[query.preset] || PRESETS.response;
    const exportedQuery = JSON.parse(JSON.stringify(query));
    if (query.preset !== "custom") delete exportedQuery.classes;
    return {
      version: "loopocel-sequence-projection/1", source: log.source, log_id: log.id,
      metadata: log.metadata, query: exportedQuery,
      matched_turn_ids: rows.filter(row => row.matched).map(row => row.turn.id),
      selected_turn_ids: rows.map(row => row.turn.id),
      turns: rows.map(row => ({...row.turn, matched: row.matched, lane_ids: Object.fromEntries(classes.map(type => [type, type === "ProcessObject" ? visibleProcessObjects(row.turn, query).map(object => object.id) : arrays(row.turn.object_ids?.[type])]))})),
      objects: log.objects, events: log.events,
      notes: ["Objects and events retain the entire source graph for evidence inspection; turns is the projection.", "Turn order and qualified relations are recorded separately. Adjacent projected rows need not have a next-turn relation."]
    };
  }

  function recordPayload(record) {
    const attrs = arrays(record?.attributes).filter(attr => attr.name === "payload");
    let value = attrs.length ? attrs[attrs.length - 1].value : {};
    if (typeof value === "string") {
      try { value = JSON.parse(value); } catch (_) { return {text: value}; }
    }
    return value || {};
  }

  function reconstructPrompt(log, turn) {
    const promptId = turn.prompt?.id || arrays(turn.object_ids?.Prompt)[0];
    if (!promptId) throw new Error("This Turn has no captured Prompt.");
    const messages = [], sourceIds = [], sources = [], visiting = new Set();
    function append(message, sourceId, path, messageIndex) {
      if (!message || typeof message !== "object" || Array.isArray(message)) throw new Error("Invalid message payload in " + sourceId);
      messages.push(JSON.parse(JSON.stringify(message))); sourceIds.push(sourceId);
      sources.push({source_id: sourceId, source_message_index: messageIndex, path: [...path]});
    }
    function expand(id, path) {
      if (visiting.has(id)) throw new Error("Prompt source cycle: " + [...path, id].join(" → "));
      const object = log.objects[id];
      if (!object) throw new Error("Missing Prompt source object: " + id);
      visiting.add(id); const value = recordPayload(object), nextPath = [...path, id];
      if (object.type === "Prompt" || object.type === "History") {
        const field = object.type === "Prompt" ? "layout" : "sources";
        if (!Array.isArray(value[field])) throw new Error("Missing ordered " + field + " in " + id);
        value[field].forEach(sourceId => {
          if (typeof sourceId !== "string") throw new Error("Invalid source reference in " + id);
          expand(sourceId, nextPath);
        });
      } else if (object.type === "Instruction") {
        if (!Array.isArray(value.messages)) throw new Error("Missing Instruction messages in " + id);
        value.messages.forEach((message, index) => append(message, id, nextPath, index));
      } else if (object.type === "Response" || object.type === "ActionResult") {
        const message = value.message || (object.type === "Response" ? value.provider?.choices?.[0]?.message : null);
        append(message, id, nextPath, 0);
      } else throw new Error("Unsupported Prompt source class " + object.type + " in " + id);
      visiting.delete(id);
    }
    expand(promptId, []);
    return {prompt_id: promptId, messages, source_ids: sourceIds, sources};
  }

  const API = {CLASSES, PRESETS, matchesTurn, selectTurns, visibleProcessObjects, gapBefore, exportSelection, reconstructPrompt};
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  root.SequenceViewModel = API;
  if (typeof document === "undefined") return;

  const $ = id => document.getElementById(id);
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  };
  const pretty = value => typeof value === "string" ? value : JSON.stringify(value, null, 2);
  const short = (value, length = 160) => {
    const text = typeof value === "string" ? value : JSON.stringify(value);
    return text && text.length > length ? text.slice(0, length) + "…" : (text || "");
  };
  const addOption = (select, value, label) => {
    const option = el("option", "", label); option.value = value; select.append(option);
  };
  const baseQuery = () => ({preset: "prompt-response-process", object_ids: [], event_ids: [], object_types: [], event_types: [], match: "any", include_history: false, context: false});
  let data, currentLog, query = baseQuery(), selectedRecord = null;

  const payload = recordPayload;

  function metadataValue(log, key) {
    const value = log.metadata?.[key];
    if (key === "skill" && (value === undefined || value === null || value === false || value === "none")) return "none";
    return value === undefined || value === null ? "unknown" : String(value);
  }

  function populateFilters() {
    for (const key of ["provider", "disclosure", "history", "skill"]) {
      const select = $(key + "-filter");
      Array.from(new Set(data.logs.map(log => metadataValue(log, key)))).sort().forEach(value => addOption(select, value, value));
      select.addEventListener("change", refreshCatalog);
    }
  }

  function refreshCatalog() {
    const matching = data.logs.filter(log => ["provider", "disclosure", "history", "skill"].every(key => !$(key + "-filter").value || metadataValue(log, key) === $(key + "-filter").value));
    const prior = currentLog?.id;
    const select = $("trace-select"); select.replaceChildren();
    matching.forEach(log => addOption(select, log.id, log.label || log.id));
    select.disabled = !matching.length;
    if (matching.some(log => log.id === prior)) select.value = prior;
    currentLog = matching.find(log => log.id === select.value) || null;
    $("catalog-count").textContent = data.logs.length + " captured trajectories · " + matching.length + " in catalog filter";
    changeLog();
  }

  function changeLog() {
    selectedRecord = null;
    query.object_ids = []; query.object_types = []; query.event_ids = []; query.event_types = [];
    $("pin-value").value = "";
    $("inspector-content").replaceChildren(el("p", "empty-copy", "Select a record in the sequence to inspect its attributes, qualified relations, and source provenance."));
    $("add-pin").disabled = !currentLog; $("export-json").disabled = !currentLog;
    if (currentLog) {
      const meta = currentLog.metadata || {};
      const success = meta.business_success === true ? "Business task: achieved" : meta.business_success === false ? "Business task: not achieved" : "Business task: not annotated";
      $("trace-summary").textContent = [currentLog.id, currentLog.turns.length + " Turns", Object.keys(currentLog.objects).length + " objects", Object.keys(currentLog.events).length + " events", "Run status: " + (meta.status || "unknown"), success].join(" · ");
    } else $("trace-summary").textContent = "No trajectories match these catalog filters. Change a filter to continue.";
    updateSuggestions(); renderPins(); renderSequence();
  }

  function updateSuggestions() {
    const list = $("pin-suggestions"); list.replaceChildren();
    if (!currentLog) return;
    const kind = $("pin-kind").value;
    const entities = Object.values(kind.startsWith("event") ? currentLog.events : currentLog.objects);
    const values = kind.endsWith("type") ? Array.from(new Set(entities.map(item => item.type))).sort() : entities.map(item => item.id).sort();
    values.forEach(value => addOption(list, value, value));
  }

  function addPin() {
    if (!currentLog) return;
    const kind = $("pin-kind").value, value = $("pin-value").value.trim();
    const entities = kind.startsWith("event") ? currentLog.events : currentLog.objects;
    const valid = kind.endsWith("type") ? Object.values(entities).some(entity => entity.type === value) : Object.hasOwn(entities, value);
    if (!valid) { $("pin-message").textContent = "Choose an " + (kind.startsWith("event") ? "event" : "object") + " identifier or type present in this trajectory."; return; }
    pinValue(PIN_KEY[kind], value);
    if (kind === "event_id") inspect(value, "event", currentLog.turns.find(turn => arrays(turn.event_ids).includes(value)) || null);
    $("pin-value").value = "";
  }

  function pinValue(key, value) {
    if (!query[key].includes(value)) query[key].push(value);
    $("pin-message").textContent = "Pins select Turns by qualified object and event involvement.";
    renderPins(); renderSequence();
  }

  function renderPins() {
    const list = $("pins"); list.replaceChildren();
    PIN_KEYS.forEach(key => query[key].forEach(value => {
      const chip = el("span", "pin-chip"), remove = el("button", "", "×");
      remove.type = "button"; remove.setAttribute("aria-label", "Remove " + key.replaceAll("_", " ") + " pin " + value);
      remove.addEventListener("click", () => {query[key] = query[key].filter(item => item !== value); renderPins(); renderSequence();});
      chip.append(el("span", "", key.replaceAll("_", " ").replace(/s$/, "") + ": " + value), remove); list.append(chip);
    }));
  }

  function lanes() { return query.preset === "custom" ? arrays(query.classes) : PRESETS[query.preset] || PRESETS.response; }

  function recordSummary(record, turn, processObject) {
    const value = payload(record);
    if (record.type === "Prompt") {
      const p = turn.prompt || {};
      return {title: (p.message_count ?? "?") + " input messages", description: arrays(p.instruction_ids).length + " Instruction · " + arrays(p.history_ids).length + " History · " + arrays(p.current_result_ids).length + " current ActionResult", role: arrays(turn.object_ids?.Response).length ? "Paired with Response via Turn" : "No captured Response in this Turn"};
    }
    if (record.type === "Response") {
      const message = value.provider?.choices?.[0]?.message || value.message || {};
      const actions = arrays(turn.actions);
      return {title: actions.length ? actions.map(action => action.name).join(" + ") : "Captured response · " + (turn.status || "status unknown"), description: short(message.content ?? value.text ?? value.content ?? value, 210), role: arrays(turn.object_ids?.Prompt).length ? "Paired with Prompt via Turn" : "No captured Prompt in this Turn"};
    }
    if (record.type === "ProcessObject") {
      const state = processObject?.state_at_end;
      return {title: state?.kind || "Process object", description: state ? "State at slice end: " + short(state, 175) : "No recorded state available at this slice", role: arrays(processObject?.roles).filter(role => query.include_history || role !== "history").join(" · ")};
    }
    if (record.type === "ActionRequest") return {title: value.name || "Action request", description: short(value.arguments), role: "Recorded request"};
    if (record.type === "Execution") return {title: "Execution · " + (value.outcome || "unknown"), description: "Inspect qualified relations for affected object involvement.", role: "actOn does not assert a write"};
    if (record.type === "History") return {title: arrays(value.sources).length + " history sources", description: short(value.sources), role: "Preserved source references"};
    if (record.type === "Instruction") return {title: "Instruction content", description: short(value.messages?.map(message => message.content).join("\n") || value), role: "Input source"};
    return {title: record.type, description: short(value), role: "Recorded object"};
  }

  function recordCard(record, turn, processObject) {
    const card = el("button", "record-card " + (record.type === "ProcessObject" ? "process-object" : record.type.toLowerCase()));
    card.type = "button"; card.dataset.recordId = record.id; card.dataset.turnId = turn.id;
    if (selectedRecord?.id === record.id && selectedRecord?.turnId === turn.id) card.classList.add("selected");
    const summary = recordSummary(record, turn, processObject);
    card.append(el("span", "record-class", record.type), el("span", "record-title", summary.title), el("span", "record-description", summary.description), el("span", "record-role", summary.role), el("span", "record-id", record.id));
    if (processObject?.change_event_ids?.length) card.append(el("span", "change-label", processObject.change_event_ids.length + " recorded creation / state-change event(s)"));
    card.addEventListener("click", () => inspect(record.id, "object", turn));
    return card;
  }

  function renderSequence() {
    const grid = $("sequence"); grid.replaceChildren();
    if (!currentLog) { grid.append(el("p", "empty-state", "No trajectory selected.")); $("sequence-summary").textContent = ""; return; }
    const rows = selectTurns(currentLog, query), selectedLanes = lanes();
    const matches = rows.filter(row => row.matched).length;
    $("sequence-summary").textContent = matches + " matching / " + currentLog.turns.length + " total Turns · " + rows.length + " displayed · " + (query.context ? "Full trace context" : "Filtered projection");
    if (!selectedLanes.length) {grid.append(el("p", "empty-state", "Select at least one object class for your custom view.")); return;}
    if (!rows.length) {grid.append(el("p", "empty-state", "No Turns satisfy these pins. Try ANY matching, include historical involvement, or remove a pin.")); return;}
    grid.style.setProperty("--lane-count", selectedLanes.length);
    grid.style.minWidth = Math.max(480, 90 + selectedLanes.length * 180) + "px";
    const header = el("div", "lane-header"); header.append(el("div", "", "Turn"));
    selectedLanes.forEach(type => header.append(el("div", "", type))); grid.append(header);
    let previous = null;
    rows.forEach(({turn, matched}) => {
      const gap = gapBefore(currentLog, previous, turn);
      if (gap.hidden) grid.append(el("div", "gap-row", gap.hidden + " Turn(s) hidden before this row · no direct adjacency implied"));
      else if (previous && !gap.recorded_next) grid.append(el("div", "gap-row", "No recorded next-turn edge between these rows"));
      const row = el("div", "turn-row " + (matched ? "is-match" : "is-muted")), label = el("div", "turn-label");
      const turnButton = el("button", "turn-number", "T" + (turn.index ?? currentLog.turns.indexOf(turn) + 1)); turnButton.type = "button";
      turnButton.setAttribute("aria-label", "Inspect " + turn.id); turnButton.addEventListener("click", () => inspect(turn.id, "object", turn));
      label.append(turnButton, el("span", "turn-position", "Row " + (currentLog.turns.indexOf(turn) + 1) + " · " + (turn.status || "unknown")));
      if (PIN_KEYS.some(key => query[key].length)) label.append(el("span", "match-label", matched ? "Matches pins" : "Context only"));
      if (previous && gap.recorded_next && !gap.hidden) label.append(el("span", "turn-position", "↓ hasNextTurn"));
      row.append(label);
      selectedLanes.forEach(type => {
        const cell = el("div", "lane-cell");
        const processObjects = type === "ProcessObject" ? visibleProcessObjects(turn, query) : [];
        const ids = type === "ProcessObject" ? processObjects.map(object => object.id) : arrays(turn.object_ids?.[type]);
        ids.forEach(id => {const record = currentLog.objects[id]; if (record) cell.append(recordCard(record, turn, processObjects.find(object => object.id === id)));});
        if (!cell.childNodes.length) cell.append(el("span", "empty-cell", "— No " + type));
        row.append(cell);
      });
      grid.append(row); previous = turn;
    });
    const trailing = currentLog.turns.length - currentLog.turns.indexOf(previous) - 1;
    if (trailing) grid.append(el("div", "gap-row", trailing + " later Turn(s) hidden by the current pins"));
  }

  function inspectorSection(parent, title) {
    const section = el("section", "inspector-section"); section.append(el("h3", "", title)); parent.append(section); return section;
  }
  function jsonDetail(parent, title, value, open = false) {
    const detail = el("details"); detail.open = open; detail.append(el("summary", "", title), el("pre", "attribute-block", pretty(value))); parent.append(detail);
  }
  function entityLink(id, kind, turn) {
    const button = el("button", "record-link", id); button.type = "button"; button.addEventListener("click", () => inspect(id, kind, turn)); return button;
  }
  function renderRelations(parent, record, turn, kind) {
    const section = inspectorSection(parent, "Qualified relations"), list = el("ul", "relation-list");
    const relations = arrays(record.relationships).map(relation => ({source: record.id, source_kind: kind, qualifier: relation.qualifier, target: relation.objectId, direction: "outgoing"}));
    if (kind === "object") {
      Object.values(currentLog.objects).forEach(object => arrays(object.relationships).filter(relation => relation.objectId === record.id).forEach(relation => relations.push({source: object.id, source_kind: "object", qualifier: relation.qualifier, target: record.id, direction: "incoming object"})));
      Object.values(currentLog.events).forEach(event => arrays(event.relationships).filter(relation => relation.objectId === record.id).forEach(relation => relations.push({source: event.id, source_kind: "event", qualifier: relation.qualifier, target: record.id, direction: "incoming event"})));
    }
    relations.forEach(relation => {
      const item = el("li"); item.append(el("span", "helper", relation.direction + " · "), entityLink(relation.source, relation.source_kind, turn), el("br"), el("span", "qualifier", relation.qualifier + " → "), entityLink(relation.target, "object", turn)); list.append(item);
    });
    section.append(list); if (!relations.length) section.append(el("p", "helper", "No recorded relations."));
  }

  function inspect(id, kind, turn) {
    const record = kind === "event" ? currentLog.events[id] : currentLog.objects[id];
    if (!record) return;
    if (record.type === "Turn") turn = currentLog.turns.find(item => item.id === id) || turn;
    selectedRecord = {id, turnId: turn?.id};
    document.querySelectorAll(".record-card").forEach(card => card.classList.toggle("selected", card.dataset.recordId === id && card.dataset.turnId === turn?.id));
    const panel = $("inspector-content"); panel.replaceChildren();
    panel.append(el("p", "inspector-badge", kind + " / " + record.type), el("h3", "inspector-id", id));
    const actions = el("div", "inspector-actions"), pin = el("button", "secondary-button", "Pin this " + kind); pin.type = "button";
    pin.addEventListener("click", () => pinValue(kind === "event" ? "event_ids" : "object_ids", id)); actions.append(pin); panel.append(actions);
    if (record.time) panel.append(el("p", "helper", "Recorded time: " + record.time));
    if (turn) panel.append(el("p", "helper", "Inspected from " + turn.id + " · slice end " + (turn.end_time || "unknown")));
    else if (kind === "event") panel.append(el("p", "helper", "No recorded Turn owner. This event is retained in the source graph and does not select a Turn."));
    if (record.type === "ProcessObject") renderProcessObject(panel, record, turn);
    if (record.type === "Prompt" && turn?.prompt?.id === id) {
      const section = inspectorSection(panel, "Prompt composition");
      section.append(el("p", "helper", "The layout below preserves source references and ordering. Select a source object to inspect its exact content."));
      jsonDetail(section, "Layout and input sources", turn.prompt, true);
      try {jsonDetail(section, "Reconstructed input messages", reconstructPrompt(currentLog, turn));}
      catch (error) {section.append(el("p", "helper", "Input reconstruction unavailable: " + error.message));}
      [...arrays(turn.prompt.instruction_ids), ...arrays(turn.prompt.history_ids), ...arrays(turn.prompt.current_result_ids)].forEach(sourceId => {section.append(entityLink(sourceId, "object", turn), el("br"));});
    }
    if (record.type === "Turn") {
      jsonDetail(panel, "Turn slice and source paths", turn, true);
      const section = inspectorSection(panel, "Events owned by this Turn");
      arrays(turn.event_ids).forEach(eventId => {section.append(entityLink(eventId, "event", turn), el("span", "helper", " · " + (currentLog.events[eventId]?.type || "unknown")), el("br"));});
    }
    renderRelations(panel, record, turn, kind);
    const attrs = inspectorSection(panel, "Exact recorded attributes");
    if (record.type === "ProcessObject") attrs.append(el("p", "helper", "This is the entire object's recorded attribute history, including later states. The state shown above is restricted to the selected Turn slice."));
    arrays(record.attributes).forEach((attribute, index) => jsonDetail(attrs, (attribute.name || "attribute") + (attribute.time ? " · " + attribute.time : "") + " [" + (index + 1) + "]", attribute.value));
    if (!arrays(record.attributes).length) attrs.append(el("p", "helper", "No attributes recorded."));
    const source = inspectorSection(panel, "Provenance"); jsonDetail(source, "Source OCEL and record identity", {log_id: currentLog.id, source: currentLog.source, kind, record_id: id, slice_turn_id: turn?.id}, true);
  }

  function renderProcessObject(panel, record, turn) {
    const slice = arrays(turn?.process_objects).find(object => object.id === record.id);
    const section = inspectorSection(panel, "State and involvement in this slice");
    if (!slice) {section.append(el("p", "helper", "This object has no involvement entry in the selected Turn slice. No state is inferred here.")); return;}
    section.append(el("p", "helper", "Roles: " + arrays(slice.roles).join(" · ")));
    section.append(el("p", "helper", "Relations show involvement, not necessarily a write. Recorded object state need not equal the stale information observed by the agent."));
    jsonDetail(section, "State at slice end · " + (slice.state_time || "unavailable"), slice.state_at_end, true);
    jsonDetail(section, "Recorded qualified paths", slice.paths || [], true);
    const events = arrays(slice.change_event_ids);
    section.append(el("p", "helper", events.length ? "Creation / state-change events owned by this Turn:" : "No creation or state-change event for this object is owned by this Turn."));
    events.forEach(eventId => {section.append(entityLink(eventId, "event", turn), el("br"));});
  }

  function wireControls() {
    $("trace-select").addEventListener("change", () => {currentLog = data.logs.find(log => log.id === $("trace-select").value); changeLog();});
    $("preset-select").addEventListener("change", () => {query.preset = $("preset-select").value; $("custom-classes").hidden = query.preset !== "custom"; renderSequence();});
    CLASSES.forEach(type => {
      const label = el("label"), check = document.createElement("input"); check.type = "checkbox"; check.value = type; check.checked = type === "Response";
      check.addEventListener("change", () => {query.classes = Array.from($("custom-classes").querySelectorAll("input:checked"), item => item.value); renderSequence();});
      label.append(check, document.createTextNode(type)); $("custom-classes").append(label);
    });
    query.classes = ["Response"];
    $("context-mode").addEventListener("change", () => {query.context = $("context-mode").value === "full"; renderSequence();});
    $("include-history").addEventListener("change", () => {query.include_history = $("include-history").checked; renderSequence();});
    $("pin-mode").addEventListener("change", () => {query.match = $("pin-mode").value; renderSequence();});
    $("pin-kind").addEventListener("change", () => {$("pin-value").value = ""; updateSuggestions();});
    $("add-pin").addEventListener("click", addPin);
    $("pin-value").addEventListener("keydown", event => {if (event.key === "Enter") {event.preventDefault(); addPin();}});
    $("reset-query").addEventListener("click", () => {
      query = {...baseQuery(), classes: ["Response"]}; $("preset-select").value = query.preset; $("context-mode").value = "matching";
      $("include-history").checked = false; $("pin-mode").value = "any"; $("custom-classes").hidden = true;
      $("custom-classes").querySelectorAll("input").forEach(check => {check.checked = check.value === "Response";});
      $("pin-value").value = ""; $("pin-message").textContent = "Pins select Turns by qualified object and event involvement."; renderPins(); renderSequence();
    });
    $("export-json").addEventListener("click", () => {
      if (!currentLog) return;
      const blob = new Blob([JSON.stringify(exportSelection(currentLog, query), null, 2)], {type: "application/json"});
      const url = URL.createObjectURL(blob), link = document.createElement("a"); link.href = url;
      link.download = "loopocel-sequence-" + currentLog.id.replace(/[^a-z0-9_-]/gi, "_") + ".json";
      document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  try {
    data = root.SEQUENCE_DATA;
    if (!data || !Array.isArray(data.logs) || !data.logs.length) throw new Error("No embedded trajectory data is available.");
    data.logs.forEach(log => {if (!log.objects || !log.events || !Array.isArray(log.turns)) throw new Error("Malformed trajectory bundle: " + log.id);});
    currentLog = data.logs.find(log => log.id.endsWith("/qwen/narrow-full/F01")) || data.logs[0];
    $("dataset-provenance").textContent = pretty({version: data.version, generated_at: data.generated_at, summary: data.summary, notes: data.notes || [], warnings: data.logs.filter(log => arrays(log.warnings).length).map(log => ({log_id: log.id, warnings: log.warnings}))});
    wireControls(); populateFilters(); refreshCatalog();
  } catch (error) {
    const main = document.querySelector("main"), message = el("div", "fatal-error", "The sequence view could not load: " + error.message);
    message.setAttribute("role", "alert"); main.replaceChildren(message);
  }
})(typeof window !== "undefined" ? window : globalThis);
