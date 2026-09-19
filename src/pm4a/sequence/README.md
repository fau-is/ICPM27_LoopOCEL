# LoopOCEL sequence views

An offline analysis module for the current nine-class LoopOCEL profile. It reads
saved OCEL evidence, builds Turn slices, and projects object lanes. It makes no
model calls and does not modify the experiment or its source logs.

## Build the Round 3 explorer

From this repository root:

```sh
PYTHONPATH=src python -m pm4a.sequence build \
  --study results/freight-ablation-round3 \
  --study results/freight-ablation-round3-skill \
  --output results/sequence-view-mvp
```

Open `results/sequence-view-mvp/index.html`. The self-contained page requires no
server, CDN or network request. The same directory contains `dataset.json` and a
source/hash manifest. Missing unpacked trajectories are read from the original
provider archives after archive and selected-member hash checks.

## Export a pinned sequence

```sh
PYTHONPATH=src python -m pm4a.sequence project \
  results/freight-ablation-round3/trajectories/qwen/narrow-full/F01/loopocel.json \
  --preset prompt-response-process \
  --object sailing:F01-A \
  --output /tmp/sailing-A-sequence.json
```

Repeat `--object`, `--event`, `--object-type` or `--event-type` for multiple pins.
Use `--match all` to require every pin in the same Turn context, `--include-history`
to include retained historical references, and `--context` to retain the full
trace while marking matching Turns. Use `--preset custom --class Response
--class Execution` for custom lanes. The three presets are `response`,
`prompt-response`, and `prompt-response-process`.

The Python API is `compile_log(native_ocel, log_id, source=None, metadata=None)`
followed by `project_view(compiled, query)`. Query keys are `preset`, optional
`classes`, `object_ids`, `event_ids`, `object_types`, `event_types`, `match`,
`include_history`, and `context`. Exports retain the full supporting object/event
graph; `turns` and each Turn's `lane_ids` identify the actual projection.

## Interpretation

- Sequence order follows `hasNextTurn`. Time breaks display ties only. Branches,
  disconnected Turns and filtered gaps do not create new continuation edges.
- Prompt and Response pair through their Turn. ProcessObject involvement retains
  explicit qualified paths through requests, executions, results and inputs.
- `actOn` does not imply a write. Only recorded creation/state-change events mark
  a change. State cards use values recorded by the slice end, not future state.
- A slice includes tool executions owned by a Turn even when their timestamps
  follow `Turn.Finished`, which marks completion of the model interaction.
- Exact event pins match occurrence owners; admitting a previous result as input
  does not move that result's original event into the consuming Turn.
- Historical involvement is optional. A retained reference is not a new execution
  and does not establish what the actor believed or which evidence it used.
- IDs are scoped to one OCEL. Separate restored worlds and provider conditions
  are never merged by repeated local IDs.


## Checks

```sh
PYTHONPATH=src python -m unittest discover -s tests -p 'test_sequence*.py' -v
node src/pm4a/sequence/viewer.test.js
```

For full-corpus Python/JavaScript projection parity and exact Prompt-message
reconstruction against the saved provider requests:

```sh
PYTHONPATH=src python tests/validate_sequence_corpus.py \
  --dataset results/sequence-view-mvp/dataset.json \
  --study-root results/freight-ablation-round3 \
  --study-root results/freight-ablation-round3-skill \
  --receipt /tmp/sequence-corpus-validation.json
```

The delivered corpus passed 31,680 projection comparisons and 2,047 reconstructed
Prompt comparisons. `results/sequence-view-mvp/validation.json` and
`corpus-validation.json` record the checks and source hashes. The optional
`viewer.dom.test.js` uses a separately installed jsdom for static DOM checks;
these do not constitute browser visual review.
