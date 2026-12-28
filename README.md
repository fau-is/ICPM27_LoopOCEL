# LoopOCEL: Object-Centric Event Logs for Intervention Analysis of Agentic Processes

Research artifact for the paper

> **LoopOCEL: Object-Centric Event Logs for Intervention Analysis of Agentic Processes**
> Weixin Wang, Felipe Toshiyuki Miamoto, Thi Hang Nguyen, Martin Matzner
> Friedrich-Alexander University Erlangen-Nuremberg, Nuremberg, Bavaria, Germany
> GenAI4PM 2027 workshop at the 8th International Conference on Process Mining (ICPM 2027).

This repository contains the **experiment code** — the simulation runtimes, the
converters that construct LoopOCEL logs, the verifiers that check those logs
against the captured evidence, the analysis and audit scripts, their test
suites, the sequence-view package and the generator of the results figure — and
the **released data** needed to re-run the reconstruction check, verify every
released trajectory against its raw capture, and recompute the intervention
analysis of the paper as well as the context-ablation and temperature tables.

The paper reports the construction checks of rounds 1, 2 and 4 and the
intervention analysis on the 240 freight trajectories of round 3 (160
context-ablation trajectories and 80 with the procedural skill). The seed
replication of round 5 and the temperature study of round 6 are additional
studies that the paper does not report.

## Layout

| Path | Contents |
|---|---|
| `src/loopocel/` | The `loopocel` package: one sub-package per experiment round, the sequence view and the shared endpoint client |
| `src/loopocel/llm.py` | The single HTTP client through which every runtime calls a model |
| `src/loopocel/freight_round1/` | Primary freight run: runtime, OCEL converter, verifier, OCEL 2.0 JSON schema |
| `src/loopocel/tau_retail_round2/` | Retail study: source fetcher, converter, verifier, transcript audit, analysis |
| `src/loopocel/freight_ablation_round3/` | Context-ablation study: scenario, runtime, verifier, analyses including the intervention analysis, procedural skill template |
| `src/loopocel/freight_fixture_round4/` | Deterministic scripted fixture: generator, checks, verifier, corpus scan |
| `src/loopocel/freight_replication_round5/` | Seed replication: runtime and analysis |
| `src/loopocel/freight_temperature_round6/` | Temperature study: runtime, treatment audit, analysis |
| `src/loopocel/sequence/` | Sequence view: model, CLI and browser viewer |
| `tests/` | Test suites, one directory per round plus `sequence/` and the endpoint-client tests |
| `data/` | Released datasets: constructed logs, sidecars, case definitions, study protocols and archives (see *Released data*) |
| `results/` | Empty output directory for verifier, analysis and runtime outputs (ignored by git) |
| `figures/` | Generator of the results figure |

Each round's sub-package is self-contained apart from a few cross-round imports
(rounds 3 to 6 import from round 1, rounds 4 to 6 from round 3).

## Environment

Python 3.11 with the pinned dependencies. Either install the package in
editable mode or put `src` on the import path:

```sh
python -m pip install -e .            # or: python -m pip install -r requirements.txt && export PYTHONPATH=src
```

The verification runs for the paper used PM4Py 2.7.23.8; the pins keep that
version because native-table reconstruction is version-sensitive. The figure
generator needs the `figures` extra (`pip install -e '.[figures]'`), and the
browser-viewer tests need Node.js.

Keep interpreter caches and temporary files outside the checkout:

```sh
export PYTHONPYCACHEPREFIX=/path/to/scratch/pycache
export TMPDIR=/path/to/scratch/tmp
```

## Running the test suites

From the repository root:

```sh
python -m unittest discover -s tests -t . -p 'test_*.py' -v
node tests/sequence/validate_sequence_corpus_node.js   # browser-viewer checks, optional
```

Most suites are offline. The intervention-analysis suite checks the paper's
counts on the released trajectories and skips that part until the two round 3
archives are unpacked. The round 5 and round 6 suites read the
context-ablation study root with its archive unpacked and its protocol written
(the *Released data* section shows both steps); before that they report the
missing protocol. Three tests read files that are not released and report a
missing file: two round 1 regression tests need development runs, and the
round 5 pipeline test needs the study's prose protocol note.

The round 4 and round 5 suites write to a scratch directory, which defaults to
the system temporary directory and is overridable:

```sh
export R04_SCRATCH=/path/to/scratch/r04
export R05_SCRATCH=/path/to/scratch/r05
```

## Third-party retail source

The public τ-bench retail trajectory file is **not redistributed here**. Fetch
it with the released fetcher, which refuses to write anything unless the bytes
match the pinned SHA-256:

```sh
python -m loopocel.tau_retail_round2.fetch_source data/tau-retail-round2/source.json
```

- Source: <https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions/gpt-5-2_sierra_2026-02-26/trajectories/gpt-5.2_high_retail_gpt-5.2_4trials.json>
- Benchmark repository: <https://github.com/sierra-research/tau2-bench>
- Pinned SHA-256: `76ad0d0a0c9b7f96cd07e8ab7efda68a266ef6d9fda74620abdad57de64e0449`

The download location is listed in `.gitignore`. Consult the benchmark
repository for the terms that govern the source file.

## Converting, verifying and analysing your own runs

```sh
# Round 1 — construct a freight log (written into the run directory) and verify it
python -m loopocel.freight_round1.convert <run-dir>
python -m loopocel.freight_round1.verify <run-dir> --output <out-dir>

# Round 2 — convert and verify the retail source
python -m loopocel.tau_retail_round2.convert data/tau-retail-round2/source.json results/tau-retail-round2/loopocel.json
python -m loopocel.tau_retail_round2.verify --source data/tau-retail-round2/source.json \
  --ocel results/tau-retail-round2/loopocel.json --output results/tau-retail-round2/verification

# Round 3 — verify one trajectory directory
python -m loopocel.freight_ablation_round3.verify <trajectory-dir> --output <out-dir>

# Round 4 — generate, convert and verify the deterministic fixture (written into <run-dir>)
python -m loopocel.freight_fixture_round4.fixture <run-dir>
python -m loopocel.freight_fixture_round4.verify_fixture <run-dir> --output <out-dir>

# Rounds 5 and 6 — analysis and treatment audit over your own study root
python -m loopocel.freight_replication_round5.analyze <study-root> --output <out-dir>
python -m loopocel.freight_temperature_round6.audit_treatment <study-root> --output <out-dir>
python -m loopocel.freight_temperature_round6.analyze <study-root> --output <out-dir>
```

The round 4 fixture is scripted and deterministic: it needs no model calls and
no retained data, so it is the quickest end-to-end check of the
generate → convert → verify path.

## Running the model-dependent experiments with your own model

Rounds 1, 3, 5 and 6 call a language model; rounds 2 and 4 do not (round 2
converts public transcripts, round 4 is scripted). Every model call goes
through one client, `src/loopocel/llm.py`, which speaks to an OpenAI-style
chat-completions server over HTTP. Point it at your own server with an
endpoint URL, the model identifier the server lists, and optionally an API key:

| Setting | Command-line flag | Environment variable | Default |
|---|---|---|---|
| endpoint URL | round 1 `--endpoint`; round 3 worker `--endpoint`; round 6 `--endpoint-gemma`, `--endpoint-qwen` | `LOOPOCEL_ENDPOINT_GEMMA`, `LOOPOCEL_ENDPOINT_QWEN` | the loopback address recorded in each study |
| model identifier | round 1 `--model`; round 3 worker `--model` | `LOOPOCEL_MODEL_GEMMA`, `LOOPOCEL_MODEL_QWEN` | the model of the paper's runs |
| API key | — | `LOOPOCEL_API_KEY` | none (sent as a bearer token, never written to any file) |

Flags win over environment variables, which win over the defaults. Before the
first generation call the runtime lists `/v1/models` and stops unless the
expected identifier is served; the identifier and the endpoint URL (never the
key) are recorded in the trajectory's `protocol.json`.

Required routes: `GET /v1/models` and `POST /v1/chat/completions`. The
requests carry the sampling parameters recorded in each study (`temperature`,
`top_p`, `seed`, a strict JSON-schema `response_format`, and the llama.cpp
keys `top_k`, `min_p`, `repeat_penalty`, `cache_prompt`,
`chat_template_kwargs`, `reasoning_effort`); a server must accept them as sent,
because the parameters are part of the captured evidence. The authors' runs
used llama.cpp's `llama-server`, which additionally offers the routes the
runtimes use to measure the uncompressed prompt before a call (`/props`,
`/apply-template`, `/tokenize`, `/v1/chat/completions/input_tokens`). When a
server does not offer them the runtime records `null` for the token count and
context size and skips the context-size guard; every generation request and
response is still captured unchanged.

Example, a fresh round 1 run and a single round 3 trajectory against a server
on `localhost:8080`:

```sh
python -m loopocel.freight_round1.run results/r01-my-run --endpoint http://127.0.0.1:8080 --model my-model
python -m loopocel.freight_ablation_round3.run prepare results/r03-my-study
LOOPOCEL_ENDPOINT_GEMMA=http://127.0.0.1:8080 LOOPOCEL_MODEL_GEMMA=my-model \
  python -m loopocel.freight_ablation_round3.run worker results/r03-my-study \
  trajectories/gemma/narrow-full/F01 --provider gemma --case F01 --disclosure narrow --history full
```

`prepare` freezes a study root (protocol, case definitions, checkpoints) and
records the hashes of the generating code; a worker refuses to run when the
code has changed since the freeze. Rounds 5 and 6 read their endpoints from
the frozen study protocol and from the flags above; the round 5 identity check
records `/health` when the server offers it.

## Which script produces which paper artifact

| Paper artifact | Produced by |
|---|---|
| Log construction evaluation: checks and introduced errors on the Gemma run, the hand-written log and the retail transcripts | `loopocel.freight_round1.verify`, `loopocel.freight_fixture_round4.verify_fixture`, `loopocel.tau_retail_round2.verify` |
| Intervention analysis: the tables of results per condition, of differing pairs and of the running example, and the counts over trajectories, pairs, Turns and repeats in the text of that section | `loopocel.freight_ablation_round3.analyze_intervention` |

Not reported in the paper; the inputs of the figure generator are the authors'
retained result files, which are not part of this repository:

| Further output | Produced by |
|---|---|
| Decision-distribution figure | `figures/experiments/stage3_counts.py` |
| Context-ablation and process tables | `loopocel.freight_ablation_round3.analyze`, `summarize_process` |
| Replication table | `loopocel.freight_replication_round5.analyze` |
| Temperature table and treatment audit | `loopocel.freight_temperature_round6.analyze`, `audit_treatment` |
| Sequence-view corpus check | `tests/sequence/validate_sequence_corpus.py` |

## Released data

| Path | Contents |
|---|---|
| `data/freight-round1/gemma-04/` | the primary witness trajectory: constructed OCEL log, provider capture, harness oracle, service journal, protocol and run result |
| `data/freight-ablation-round3/cases/` | the twenty authored case definitions of the context-ablation study |
| `data/freight-ablation-round3/trajectories/` | per trajectory: the constructed OCEL log and the three sidecars the analysis reads (`protocol.json`, `run-result.json`, `decision-index.json`) |
| `data/freight-ablation-round3-skill/trajectories/` | the guidance-extension cohort, same four files per trajectory; its case definitions are derived from the baseline and are not duplicated |
| `data/freight-ablation-round3/provider-captures-and-checkpoints.tar.gz` | per trajectory: the raw provider request and response files (`provider/turn-*`), `capture.jsonl`, `service.jsonl` and `harness-oracle.json`; plus the twenty frozen initial-state checkpoints that the verifier binds |
| `data/freight-ablation-round3-skill/provider-captures-and-checkpoints.tar.gz` | the same for the guidance-extension cohort |
| `data/freight-replication-round5/` | seed replication (100 trajectories on five worlds): frozen study protocol, case definitions, the same four files per trajectory, and an archive of captures and checkpoints |
| `data/freight-temperature-round6/` | temperature study (144 trajectories): frozen study protocol, case definitions, evidence manifest, the same four files per trajectory, and an archive of captures and checkpoints |

The frozen study protocols of rounds 5 and 6 record the code hashes and paths
of the authors' checkout at freeze time; they are historical records and are
not re-checked by the released analyses.

Unpack the archives once, before any `prepare` step. They hold the raw captures
and the frozen initial-state checkpoints whose hashes the per-trajectory
`protocol.json` files record:

```sh
for round in freight-ablation-round3 freight-ablation-round3-skill \
             freight-replication-round5 freight-temperature-round6; do
  tar -xzf "data/$round/provider-captures-and-checkpoints.tar.gz" -C "data/$round"
done
```

Re-run the reconstruction check on the witness:

```sh
python -m loopocel.freight_round1.verify data/freight-round1/gemma-04 --output results/witness
```

Recompute the intervention analysis of the paper. It reads the 240 trajectories
of the two round 3 roots with their archives unpacked, needs no `prepare` step
and no model call, and uses only the Python standard library:

```sh
python -m loopocel.freight_ablation_round3.analyze_intervention data/freight-ablation-round3 \
  --skill data/freight-ablation-round3-skill --output results/intervention-analysis
```

It prints the three tables and writes `summary.json` (all computed counts), `tables.md`,
`runs.csv` (one row per trajectory) and `pairs.csv` (one row per pair). The
directory names map to the paper's terms as follows: `gemma` and `qwen` are the
two model setups, `headless` is the setting without history, and the `-skill`
conditions are narrow disclosure with the procedural skill. Operations,
outcomes, targets, booking outcomes and the results a Prompt holds are read from
the LoopOCEL logs; the saved requests give the submitted input, and the saved
requests, responses and service records are used to check the reading of each
log Turn by Turn.

Recompute the context-ablation tables. The study protocol is not shipped; write
it first from the released case definitions, which needs no model calls.
`prepare` keeps the frozen checkpoints it finds in place (after checking that
each holds its case's initial state), so the case files it writes are identical
to the released ones:

```sh
python -m loopocel.freight_ablation_round3.run prepare data/freight-ablation-round3
python -m loopocel.freight_ablation_round3.analyze data/freight-ablation-round3 --output results/r03-analysis
```

Recompute the guidance-extension tables. Its protocol and case definitions are
written from the baseline, again without model calls:

```sh
python -m loopocel.freight_ablation_round3.skill_run prepare data/freight-ablation-round3-skill \
  --baseline data/freight-ablation-round3
python -m loopocel.freight_ablation_round3.analyze_skill data/freight-ablation-round3-skill \
  --baseline data/freight-ablation-round3 --output results/r03-skill-analysis
```

### Verifying trajectories against their captures

With the archives unpacked and the context-ablation protocols written, verify
any released freight trajectory against its capture and checkpoint:

```sh
python -m loopocel.freight_ablation_round3.verify \
  data/freight-ablation-round3/trajectories/qwen/narrow-full/F01 --output results/verify-F01
```

The seed-replication and temperature roots ship their frozen study protocols
and case definitions, so they need no `prepare` step; verify their trajectories
with the same command.

Recompute the temperature tables and the treatment audit. The analysis rehashes
the captured evidence from the unpacked archive; the context-ablation and
seed-replication roots serve as read-only temperature-0.7 references, and the
context-ablation root needs its `prepare` step:

```sh
python -m loopocel.freight_temperature_round6.analyze data/freight-temperature-round6 \
  --output results/r06-analysis --reference r03=data/freight-ablation-round3 \
  --reference r05=data/freight-replication-round5 --bootstrap 2000
python -m loopocel.freight_temperature_round6.audit_treatment data/freight-temperature-round6 \
  --output results/r06-analysis
```

The seed-replication analysis (`loopocel.freight_replication_round5.analyze`)
binds every trajectory to an execution manifest that also hashes files not
released here (verification receipts and provider property dumps), so it does
not run on this repository; the seed-replication records can be inspected and
verified trajectory by trajectory. Verification receipts are not shipped for any
round; the verifier writes its own.

## Reproducibility scope

This repository is deliberately minimal. It supports three things:

- **Regenerate what is deterministic or public.** The round 4 fixture is
  generated, converted and verified by the code alone
  (`loopocel.freight_fixture_round4.fixture` → `verify_fixture`). The round 2
  retail study runs from the public source: fetch it with
  `loopocel.tau_retail_round2.fetch_source`, then convert and verify with the
  released code. Neither needs any file from the authors' runs.
- **Recompute the model-dependent studies** from the released logs with the
  released analysis code: `analyze_intervention` of round 3 reproduces the
  tables of the paper's intervention analysis and the counts listed above; `analyze` of rounds 3
  and 6 and `audit_treatment` of round 6 reproduce the tables of the further
  studies; the round 5 analysis is bound to a retained execution manifest and
  does not run here.
- **Re-run the reconstruction check** on a complete witness trajectory with
  `loopocel.freight_round1.verify`, and the per-trajectory verification of
  every released freight trajectory against its raw capture with
  `loopocel.freight_ablation_round3.verify`.

Verification receipts, analysis outputs, the round 5 execution manifest, the
authors' result notes and the round 1 development runs are not part of this
repository; the released verifiers and analysis scripts regenerate their own
outputs, and the retained records are available on request.

## Licence

The code is released under the MIT licence (`LICENSE`) and the data under
`data/` under the Creative Commons Attribution 4.0 licence (`LICENSE-DATA`).
The OCEL 2.0 JSON schema in `src/loopocel/freight_round1/` is the unchanged
file published by ocel-standard.org, and the τ-bench retail source is governed
by the terms of its benchmark repository.
