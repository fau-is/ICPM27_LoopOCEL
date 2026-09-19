/* Node worker for validate_sequence_corpus.py; does not start a browser. */
"use strict";
const fs = require("node:fs");
const crypto = require("node:crypto");
const readline = require("node:readline");
const {isDeepStrictEqual} = require("node:util");

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === "object")
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
  return value;
}

function compact(result) {
  return Object.fromEntries([
    ...["version", "log_id", "source", "query", "matched_turn_ids", "selected_turn_ids"]
      .map(key => [key, result[key]]),
    ["turns", result.turns.map(turn => ({id: turn.id, matched: turn.matched, lane_ids: turn.lane_ids}))]
  ]);
}

async function main() {
  const [datasetPath, planPath, oraclePath, modulePath] = process.argv.slice(2);
  const dataset = JSON.parse(fs.readFileSync(datasetPath, "utf8"));
  const logs = new Map(dataset.logs.map(log => [log.id, log]));
  const expected = JSON.parse(fs.readFileSync(oraclePath, "utf8"));
  const api = require(modulePath);
  const result = {node: process.version, logs: logs.size, projection_checks: 0,
    prompt_checks: 0, mismatch_count: 0, mismatches: []};
  const mismatch = value => {
    result.mismatch_count++;
    if (result.mismatches.length < 30) result.mismatches.push(value);
  };
  for await (const line of readline.createInterface({input: fs.createReadStream(planPath), crlfDelay: Infinity})) {
    const test = JSON.parse(line), log = logs.get(test.log_id);
    try {
      const actual = api.exportSelection(log, test.query);
      const original = new Map(log.turns.map(turn => [turn.id, turn]));
      if (actual.objects !== log.objects || actual.events !== log.events)
        mismatch({kind: "source-preservation", log_id: log.id, label: test.label});
      for (const turn of actual.turns) {
        const {matched, lane_ids, ...retained} = turn;
        if (!isDeepStrictEqual(retained, original.get(turn.id)))
          mismatch({kind: "turn-evidence-preservation", log_id: log.id, label: test.label, turn: turn.id});
      }
      if (!isDeepStrictEqual(compact(actual), test.expected))
        mismatch({kind: "projection", log_id: log.id, label: test.label, query: test.query});
    } catch (error) {
      mismatch({kind: "projection-error", log_id: log.id, label: test.label, error: error.message});
    }
    result.projection_checks++;
  }
  const checked = new Set();
  for (const log of logs.values()) for (const turn of log.turns) {
    const key = log.id + "::" + turn.id;
    checked.add(key); result.prompt_checks++;
    try {
      const messages = api.reconstructPrompt(log, turn).messages;
      const actual = crypto.createHash("sha256").update(JSON.stringify(canonical(messages))).digest("hex");
      if (actual !== expected[key]) mismatch({kind: "prompt", key, actual, expected: expected[key]});
    } catch (error) {
      mismatch({kind: "prompt-error", key, error: error.message});
    }
  }
  for (const key of Object.keys(expected)) if (!checked.has(key)) mismatch({kind: "unchecked-prompt-oracle", key});
  process.stdout.write(JSON.stringify(result));
}
main().catch(error => { process.stderr.write(error.stack + "\n"); process.exitCode = 1; });
