"use strict";
const assert = require("node:assert/strict");
const {matchesTurn, selectTurns, visibleProcessObjects, gapBefore, exportSelection, reconstructPrompt} = require("./viewer.js");

const objects = {
  "turn:1": {id: "turn:1", type: "Turn"}, "turn:2": {id: "turn:2", type: "Turn"}, "turn:3": {id: "turn:3", type: "Turn"},
  "response:1": {id: "response:1", type: "Response"}, "response:2": {id: "response:2", type: "Response"},
  "sailing:A": {id: "sailing:A", type: "ProcessObject"}, "sailing:B": {id: "sailing:B", type: "ProcessObject"}
};
const events = {"event:1": {id: "event:1", type: "Response.Recorded"}, "event:2": {id: "event:2", type: "ProcessObject.StateChanged"}};
const turns = [
  {id: "turn:1", active_object_ids: ["turn:1", "response:1", "sailing:A"], history_object_ids: [], event_ids: ["event:1"], next_ids: ["turn:2"], process_objects: [{id: "sailing:A", roles: ["actOn"]}]},
  {id: "turn:2", active_object_ids: ["turn:2", "response:2", "sailing:B"], history_object_ids: ["response:1", "sailing:A"], event_ids: ["event:2"], next_ids: [], process_objects: [{id: "sailing:A", roles: ["history"]}, {id: "sailing:B", roles: ["current_input", "actOn"]}]},
  {id: "turn:3", active_object_ids: ["turn:3", "sailing:B"], history_object_ids: [], event_ids: [], next_ids: [], process_objects: []}
];
const log = {id: "one", objects, events, turns, source: {path: "fixture.json", sha256: "fixture"}, metadata: {provider: "fixture"}};
const query = {object_ids: [], object_types: [], event_ids: [], event_types: [], match: "any", include_history: false, context: false};

assert.equal(selectTurns(log, query).length, 3, "No pins select every Turn");
assert.deepEqual(selectTurns(log, {...query, object_ids: ["sailing:A"]}).map(row => row.turn.id), ["turn:1"]);
assert.deepEqual(selectTurns(log, {...query, object_ids: ["sailing:A"], include_history: true}).map(row => row.turn.id), ["turn:1", "turn:2"]);
assert.equal(matchesTurn(log, turns[1], {...query, object_ids: ["sailing:A", "sailing:B"], match: "all", include_history: true}), true);
assert.equal(matchesTurn(log, turns[1], {...query, object_ids: ["sailing:A", "sailing:B"], match: "all"}), false);
assert.deepEqual(selectTurns(log, {...query, event_ids: ["event:2"]}).map(row => row.turn.id), ["turn:2"], "Shared process objects must not expand event ownership");
assert.deepEqual(selectTurns(log, {...query, event_types: ["ProcessObject.StateChanged"], include_history: true}).map(row => row.turn.id), ["turn:2"]);
assert.equal(matchesTurn(log, turns[0], {...query, object_types: ["Response"], event_types: ["ProcessObject.StateChanged"], match: "all"}), false);
assert.deepEqual(selectTurns(log, {...query, object_ids: ["missing"]}), []);
assert.deepEqual(selectTurns(log, {...query, object_ids: ["sailing:A"], context: true}).map(row => row.matched), [true, false, false]);
assert.deepEqual(visibleProcessObjects(turns[1], query).map(object => object.id), ["sailing:B"]);
assert.equal(visibleProcessObjects(turns[1], {...query, include_history: true}).length, 2);
assert.deepEqual(gapBefore(log, turns[0], turns[2]), {hidden: 1, recorded_next: false});
assert.deepEqual(gapBefore(log, turns[0], turns[1]), {hidden: 0, recorded_next: true});
assert.deepEqual(gapBefore(log, turns[1], turns[2]), {hidden: 0, recorded_next: false}, "Adjacent sorted rows can be disconnected");
assert.deepEqual(gapBefore(log, null, turns[2]), {hidden: 2, recorded_next: false});
const exported = exportSelection(log, {...query, object_ids: ["sailing:A"], context: true});
assert.deepEqual(exported.matched_turn_ids, ["turn:1"]);
assert.equal(exported.turns.length, 3);
assert.deepEqual(exported.selected_turn_ids, ["turn:1", "turn:2", "turn:3"]);
assert.equal(exported.objects["sailing:B"].id, "sailing:B", "Evidence graph retained for resolving qualified paths");
exported.query.object_ids.push("changed");
assert.equal(query.object_ids.length, 0, "Export should not mutate UI query");
assert.equal(JSON.stringify(log).includes("matched"), false, "Projection must not mutate source slices");
assert.equal(visibleProcessObjects({process_objects: [{id: "sailing:A", roles: [], change_event_ids: ["event:2"]}]}, query).length, 1, "An owned state-change event is direct involvement without an O2O role");
const projected = exportSelection(log, {...query, preset: "prompt-response-process", object_ids: ["sailing:B"]});
assert.deepEqual(projected.turns[0].lane_ids.ProcessObject, ["sailing:B"], "Exported process-object lanes gate history");
assert.equal(projected.version, "loopocel-sequence-projection/1");
assert.equal(Object.hasOwn(exportSelection(log, {...query, preset: "response", classes: ["Prompt"]}).query, "classes"), false, "Hidden custom classes cannot override an exported preset");
const object = (id, type, value) => ({id, type, attributes: [{name: "payload", value}]});
const promptLog = {objects: {
  p0: object("p0", "Prompt", {layout: ["instruction"]}),
  p1: object("p1", "Prompt", {layout: ["history", "result"]}),
  instruction: object("instruction", "Instruction", {messages: [{role: "system", content: "Guide"}, {role: "user", content: "Task"}]}),
  history: object("history", "History", {sources: ["p0", "r0", "result", "r1"]}),
  r0: object("r0", "Response", {message: {role: "assistant", content: "Query", reasoning_content: "Recorded reasoning"}}),
  r1: object("r1", "Response", {message: {role: "assistant", content: "Decision"}}),
  result: object("result", "ActionResult", {message: {role: "tool", content: "Result", tool_call_id: "call-1"}})
}};
const reconstructed = reconstructPrompt(promptLog, {prompt: {id: "p1"}});
assert.deepEqual(reconstructed.messages.map(message => message.content), ["Guide", "Task", "Query", "Result", "Decision", "Result"], "History interleaving and deliberate repeated admission survive");
assert.deepEqual(reconstructed.source_ids, ["instruction", "instruction", "r0", "result", "r1", "result"]);
assert.deepEqual(reconstructed.sources[0].path, ["p1", "history", "p0", "instruction"]);
assert.equal(reconstructed.messages[2].reasoning_content, "Recorded reasoning");
assert.equal(reconstructed.messages[3].tool_call_id, "call-1");
reconstructed.messages[0].content = "Mutated";
assert.equal(reconstructPrompt(promptLog, {prompt: {id: "p1"}}).messages[0].content, "Guide", "Returned messages do not mutate source payloads");
assert.throws(() => reconstructPrompt(promptLog, {prompt: {id: "missing"}}), /Missing Prompt source/);
const cyclic = {objects: {...promptLog.objects, p0: object("p0", "Prompt", {layout: ["history"]})}};
assert.throws(() => reconstructPrompt(cyclic, {prompt: {id: "p1"}}), /Prompt source cycle/);
assert.throws(() => reconstructPrompt({objects: {p1: object("p1", "Prompt", {})}}, {prompt: {id: "p1"}}), /Missing ordered layout/);
assert.throws(() => reconstructPrompt(promptLog, {}), /no captured Prompt/);
console.log("36 sequence-view model assertions passed");
