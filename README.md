# LoopOCEL: Object-Centric Tracing of Agentic Processes

Research artifact for the paper

> **LoopOCEL: Object-Centric Tracing of Agentic Processes**
> Weixin Wang, Felipe Toshiyuki Miamoto, Thi Hang Nguyen, Martin Matzner
> Friedrich-Alexander University Erlangen-Nuremberg, Nuremberg, Bavaria, Germany
> Submitted to the 8th International Conference on Process Mining (ICPM 2027).

This repository contains the **experiment code** — the simulation runtimes, the
converters that construct LoopOCEL logs, the verifiers that check those logs
against the captured evidence, the analysis and audit scripts, their test
suites, the sequence-view package and the generator of the results figure — and
the **minimal data** needed to re-run the reconstruction check, verify every
released trajectory against its raw capture, and recompute the context-ablation
and temperature tables.

## Layout

| Path | Contents |
|---|---|
| `experiments/freight_round1/` | Primary freight run: runtime, OCEL converter, verifier, OCEL 2.0 JSON schema |
| `experiments/tau_retail_round2/` | Retail study: source fetcher, converter, verifier, transcript audit, analysis |
| `experiments/freight_ablation_round3/` | Context-ablation study: scenario, runtime, verifier, analyses, procedural skill template |
| `experiments/freight_fixture_round4/` | Deterministic scripted fixture: generator, checks, verifier, corpus scan |
| `experiments/freight_replication_round5/` | Seed replication: runtime and analysis |
| `experiments/freight_temperature_round6/` | Temperature study: runtime, treatment audit, analysis |
| `src/pm4a/sequence/` | Sequence-view package: model, CLI and browser viewer |
| `tests/` | Sequence-view test suites (Python and Node) |
| `figures/` | Generator of the results figure |

Each experiment package is self-contained apart from a small number of
cross-round imports (round 4 and round 6 import from rounds 1 and 3). Run
commands from the repository root so that `experiments.<package>` resolves.

## Environment

Python 3.11 with the pinned dependencies:

```sh
python -m pip install -r requirements.txt
```

The verification runs for the paper used PM4Py 2.7.23.8; `requirements.txt`
pins that version because native-table reconstruction is version-sensitive.
Node.js is additionally required for the browser-viewer tests
(`tests/validate_sequence_corpus_node.js`).

Keep interpreter caches and temporary files outside the checkout:

```sh
export PYTHONPYCACHEPREFIX=/path/to/scratch/pycache
export TMPDIR=/path/to/scratch/tmp
```

## Running the test suites

Each experiment package carries a `tests_*.py` suite; the sequence-view
suites live in `tests/`. From the repository root:

```sh
for suite in experiments/freight_round1 experiments/tau_retail_round2 \
             experiments/freight_ablation_round3 \
             experiments/freight_fixture_round4 \
             experiments/freight_replication_round5 \
             experiments/freight_temperature_round6; do
  python -m unittest discover -s "$suite" -p 'tests_*.py' -v
done

PYTHONPATH=src python -m unittest discover -s tests -p 'test_sequence_*.py' -v
```

### Tests that require the separate evidence bundle

Some tests read retained trajectories, captures or manifests from the authors'
runs. Those files are **not** part of this repository. The tests are left in
place and skip or fail depending on how each suite handles a missing input:

| Suite | Reads from |
|---|---|
| `experiments/freight_ablation_round3` (`tests_analysis_skill.py`) | `results/freight-ablation-round3/trajectories/...` |
| `experiments/freight_fixture_round4` (`corpus_scan.py`) | `results/freight-round1/`, `results/freight-ablation-round3*/` |
| `experiments/freight_replication_round5` (`tests_replication.py`) | `results/freight-ablation-round3/` |
| `experiments/freight_temperature_round6` (`tests_capture.py`) | `results/freight-ablation-round3/` |
| `tests/test_sequence_view.py` (`RealSequenceIntegrationTests`) | `results/freight-ablation-round3/trajectories/...` under the repository root, or `LOOPOCEL_WORKSPACE` when set; skips when absent |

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
python experiments/tau_retail_round2/fetch_source.py data/tau-retail-round2/source.json
```

- Source: <https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions/gpt-5-2_sierra_2026-02-26/trajectories/gpt-5.2_high_retail_gpt-5.2_4trials.json>
- Benchmark repository: <https://github.com/sierra-research/tau2-bench>
- Pinned SHA-256: `76ad0d0a0c9b7f96cd07e8ab7efda68a266ef6d9fda74620abdad57de64e0449`

The download location is listed in `.gitignore`. Consult the benchmark
repository for the terms that govern the source file.

## Converting, verifying and analysing your own runs

```sh
# Round 1 — construct and verify a freight log
python experiments/freight_round1/convert.py <run-dir> --output <out-dir>
python experiments/freight_round1/verify.py <run-dir> --output <out-dir>

# Round 2 — convert and verify the retail source
python experiments/tau_retail_round2/convert.py data/tau-retail-round2/source.json --output <out-dir>
python experiments/tau_retail_round2/verify.py <out-dir> --output <out-dir>

# Round 3 — verify one trajectory directory
python experiments/freight_ablation_round3/verify.py <trajectory-dir> --output <out-dir>

# Round 4 — generate, convert and verify the deterministic fixture
python experiments/freight_fixture_round4/fixture.py --output <fixture-dir>
python experiments/freight_fixture_round4/verify_fixture.py <fixture-dir>/run-1 --output <out-dir>

# Rounds 5 and 6 — analysis and treatment audit over your own study root
python experiments/freight_replication_round5/analyze.py <study-root> --output <out-dir>
python experiments/freight_temperature_round6/audit_treatment.py <study-root> --output <out-dir>
python experiments/freight_temperature_round6/analyze.py <study-root> --output <out-dir>
```

The round 4 fixture is scripted and deterministic: it needs no model calls and
no retained data, so it is the quickest end-to-end check of the
generate → convert → verify path.

Running the freight runtimes for new trajectories requires an OpenAI-compatible
inference endpoint; each runtime takes the endpoint as a command-line argument
and defaults to a local address.

## Which script produces which paper artifact

Named without their outputs; the underlying inputs are the authors' retained
result files, which are not part of this repository.

| Paper artifact | Produced by |
|---|---|
| Figure `stage3-decision-counts` (decision distributions) | `figures/experiments/stage3_counts.py` |
| Evaluation-table per-log check counts | each round's `verify.py` / `verify_fixture.py` |
| Context-ablation and process tables | `experiments/freight_ablation_round3/analyze.py`, `summarize_process.py` |
| Replication table | `experiments/freight_replication_round5/analyze.py` |
| Temperature table and treatment audit | `experiments/freight_temperature_round6/analyze.py`, `audit_treatment.py` |
| Sequence-view corpus check | `tests/validate_sequence_corpus.py` |

## Released data

| Path | Contents |
|---|---|
| `results/freight-round1/gemma-04/` | the primary witness trajectory: constructed OCEL log, provider capture, harness oracle, service journal, protocol and run result |
| `results/freight-ablation-round3/cases/` | the twenty authored case definitions of the context-ablation study |
| `results/freight-ablation-round3/trajectories/` | per trajectory: the constructed OCEL log and the three sidecars the analysis reads (`protocol.json`, `run-result.json`, `decision-index.json`) |
| `results/freight-ablation-round3-skill/trajectories/` | the guidance-extension cohort, same four files per trajectory; its case definitions are derived from the baseline and are not duplicated |
| `results/freight-ablation-round3/provider-captures-and-checkpoints.tar.gz` | per trajectory: the raw provider request and response files (`provider/turn-*`), `capture.jsonl`, `service.jsonl` and `harness-oracle.json`; plus the twenty frozen initial-state checkpoints that the verifier binds |
| `results/freight-ablation-round3-skill/provider-captures-and-checkpoints.tar.gz` | the same for the guidance-extension cohort |
| `results/freight-replication-round5/` | seed replication (100 trajectories on five worlds): frozen study protocol, case definitions, the same four files per trajectory, and an archive of captures and checkpoints |
| `results/freight-temperature-round6/` | temperature study (144 trajectories): frozen study protocol, case definitions, evidence manifest, the same four files per trajectory, and an archive of captures and checkpoints |

Re-run the reconstruction check on the witness:

```sh
python experiments/freight_round1/verify.py results/freight-round1/gemma-04 --output <out-dir>
```

Recompute the context-ablation tables. The study protocol is not shipped; write
it first from the released case definitions, which needs no model calls:

```sh
python experiments/freight_ablation_round3/run.py prepare results/freight-ablation-round3
python experiments/freight_ablation_round3/analyze.py results/freight-ablation-round3 --output <out-dir>
```

Recompute the guidance-extension tables. Its protocol and case definitions are
written from the baseline, again without model calls:

```sh
python experiments/freight_ablation_round3/skill_run.py prepare results/freight-ablation-round3-skill \
  --baseline results/freight-ablation-round3
python experiments/freight_ablation_round3/analyze_skill.py results/freight-ablation-round3-skill \
  --baseline results/freight-ablation-round3 --output <out-dir>
```

Verify a context-ablation trajectory against its raw capture. The archives hold
the captures and the frozen checkpoints; `prepare` refuses to run on a root that
already has checkpoints, so write the protocols first and extract afterwards
(extraction replaces the regenerated checkpoints with the frozen ones, whose
hashes the per-trajectory `protocol.json` files record):

```sh
python experiments/freight_ablation_round3/run.py prepare results/freight-ablation-round3
python experiments/freight_ablation_round3/skill_run.py prepare results/freight-ablation-round3-skill \
  --baseline results/freight-ablation-round3
tar -xzf results/freight-ablation-round3/provider-captures-and-checkpoints.tar.gz \
  -C results/freight-ablation-round3
tar -xzf results/freight-ablation-round3-skill/provider-captures-and-checkpoints.tar.gz \
  -C results/freight-ablation-round3-skill
python experiments/freight_ablation_round3/verify.py \
  results/freight-ablation-round3/trajectories/qwen/narrow-full/F01 --output <out-dir>
```

Verify the seed-replication and temperature trajectories the same way. Their
roots ship the frozen study protocol and case definitions, so no `prepare` step
is needed:

```sh
tar -xzf results/freight-replication-round5/provider-captures-and-checkpoints.tar.gz \
  -C results/freight-replication-round5
tar -xzf results/freight-temperature-round6/provider-captures-and-checkpoints.tar.gz \
  -C results/freight-temperature-round6
python experiments/freight_ablation_round3/verify.py \
  results/freight-replication-round5/trajectories/qwen/narrow-full/r1/F01 --output <out-dir>
```

Recompute the temperature tables and the treatment audit. The analysis rehashes
the captured evidence, so extract the temperature archive first; the
context-ablation and seed-replication roots serve as read-only temperature-0.7
references, and the context-ablation root needs its `prepare` step:

```sh
python experiments/freight_temperature_round6/analyze.py results/freight-temperature-round6 \
  --output <out-dir> --reference r03=results/freight-ablation-round3 \
  --reference r05=results/freight-replication-round5 --bootstrap 2000
python experiments/freight_temperature_round6/audit_treatment.py results/freight-temperature-round6 \
  --output <out-dir>
```

The seed-replication analysis (`experiments/freight_replication_round5/analyze.py`)
binds every trajectory to an execution manifest that also hashes files not
released here (verification receipts and provider property dumps), so it does
not run on this repository; the seed-replication records can be inspected and
verified trajectory by trajectory. Verification receipts are not shipped for any
round; the verifier writes its own.

## Reproducibility scope

This repository is deliberately minimal. It supports three things:

- **Regenerate what is deterministic or public.** The round 4 fixture is
  generated, converted and verified by the code alone
  (`experiments/freight_fixture_round4/fixture.py` → `verify_fixture.py`). The
  round 2 retail study runs from the public source: fetch it with
  `experiments/tau_retail_round2/fetch_source.py`, then convert and verify with
  the released code. Neither needs any file from the authors' runs.
- **Recompute the model-dependent studies** from the released logs with the
  released analysis code: `analyze.py` of rounds 3 and 6 and
  `audit_treatment.py` of round 6 reproduce the reported tables; the round 5
  analysis is bound to a retained execution manifest and does not run here.
- **Re-run the reconstruction check** on a complete witness trajectory with
  `experiments/freight_round1/verify.py`, and the per-trajectory verification
  of every released freight trajectory against its raw capture with
  `experiments/freight_ablation_round3/verify.py`.

Verification receipts, analysis outputs, the round 5 execution manifest, the
authors' result notes and the round 1 development runs are not part of this
repository; the released verifiers and analysis scripts regenerate their own
outputs, and the retained records are available on request.

## Licence

The code is released under the MIT licence (`LICENSE`) and the data under
`results/` under the Creative Commons Attribution 4.0 licence (`LICENSE-DATA`).
The OCEL 2.0 JSON schema in `experiments/freight_round1/` is the unchanged file
published by ocel-standard.org, and the τ-bench retail source is governed by
the terms of its benchmark repository.
