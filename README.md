# RoundValue

**A reproducible framework for deciding when another round of multi-agent debate is worth the cost.**

RoundValue studies adaptive stopping in a fixed multi-agent debate topology. For each task, it records a complete debate trajectory of up to five rounds, learns a continuation policy from trajectory prefixes, and compares that policy with fixed-round baselines, a single-agent baseline, and a trajectory oracle.

This repository contains the executable research artifacts: source code, frozen configurations, benchmark files, trajectories, results, and visualization utilities. The paper manuscript, submission figures, and bibliography are maintained separately.

## Highlights

- **Frozen debate protocol:** Planner, Analyst, Critic, and Writer roles follow one fixed two-stage communication graph.
- **Adaptive stopping:** after a complete Writer checkpoint, the policy chooses `STOP` or `CONTINUE` for the next round.
- **Leakage-aware design:** online agents and the stopping policy never receive reference answers, hidden tests, future outputs, or offline judge information.
- **Paired single-agent baseline:** every experiment automatically evaluates an independent one-call solver on the same tasks and model.
- **Deterministic offline evaluation:** scoring, label construction, policy fitting, threshold selection, replay, and reporting do not call a model API.
- **Auditable artifacts:** each run freezes its benchmark, configuration, source snapshot, command, model selection, Git state, responses, tokens, latency, retries, and errors.

## Quick start

RoundValue requires Python 3.11 or newer. On macOS, do not use the system `/usr/bin/python3`, which may still be Python 3.9.

```bash
conda create -n roundvalue python=3.11 -y
conda activate roundvalue
python -m pip install -e .
```

Add an API key as described below, then run the three workflow commands in order:

```bash
# 1. Run the real-API acceptance gate.
roundvalue smoke

# 2. Collect one benchmark and run the deterministic offline analysis.
roundvalue run \
  --benchmark benchmark/mmlu_pro/MMLU-Pro-500.json \
  --smoke-run-id <SMOKE_RUN_ID>

# 3. Render the report and charts.
roundvalue visualize --run-id <RUN_ID>
```

The `roundvalue smoke|run|visualize` commands are direct aliases for:

```text
scripts/step1_smoke.py
scripts/step2_run.py
scripts/step3_visualize.py
```

They preserve the scripts' arguments, gates, and exit codes; they do not introduce another experiment stage.

> [!IMPORTANT]
> `roundvalue smoke` and the collection phase of `roundvalue run` make real, potentially billable API requests. The smoke gate must pass with the same model profile used by the main run.

## API keys

Use environment variables:

```bash
export DEEPSEEK_API_KEY="..."
export OPENAI_API_KEY="..."
```

Or create `.secret/model_key.json` in the repository root:

```json
{
  "deepseek": {
    "api_key": "your-api-key"
  },
  "openai": {
    "api_key": "your-api-key"
  }
}
```

The `.secret/` directory is ignored by Git. Keys are not written to trajectories, results, or run logs. There is no mock-provider fallback: invalid credentials, network failures, invalid model output, or scoring failures cause the smoke gate to fail.

## Experiment workflow

| Step | Command | Responsibility | Model API |
|---|---|---|---|
| 1 | `roundvalue smoke` | Exercise the selected model, one debate round, the single-agent baseline, JSON validation, scoring, accounting, and persistence on repository acceptance tasks | Yes |
| 2 | `roundvalue run` | Collect 1–5 debate rounds and one single-agent observation per task, then score, build labels, fit the policy, select a threshold, and evaluate it | Collection only |
| 3 | `roundvalue visualize` | Produce task-level CSV, a self-contained HTML/SVG report, five policy-level PNG charts, and a short conclusion | No |

The gates are strict:

1. Every smoke task must receive a score of 1. Smoke data uses a separate run with the `smoke` split and never enters paper results.
2. A main run must reference a passed smoke run created with the same model profile, configuration hashes, and source snapshot. If collection is interrupted, rerun the same command with `--run-id <RUN_ID>`; only failed or missing debate and single-agent components are retried.
3. Visualization reads only `results/<RUN_ID>/`. It cannot change trajectories, scores, labels, or policy decisions.

An optional, fully offline utility regenerates the publication figures from compatible completed runs:

```bash
python scripts/step4_paper_figures.py
```

This utility is separate from the three-command experimental workflow and has no model or network path.

## Frozen debate protocol

One round contains the following directed acyclic graph:

```text
P1 / A1 / C1  (parallel; task only)
       │
       ▼
D1 = deterministic JSON packet [P1, A1, C1]
       │
       ▼
P2 / A2 / C2  (parallel; D1 + previous Writer checkpoint)
       │
       ▼
W-packet = [P1, A1, C1, P2, A2, C2]
       │
       ▼
Writer → {answer, reasoning_summary}
```

`P`, `A`, `C`, and `W` denote Planner, Analyst, Critic, and Writer. `D1` and `W-packet` are deterministic JSON aggregation nodes, not agents, so they add no model calls.

Each round has exactly seven **logical model calls**: `P1`, `A1`, `C1`, `P2`, `A2`, `C2`, and `Writer`. Network retries and bounded format-repair attempts are recorded separately and do not change that definition. A task runs for at most five rounds.

The Writer checkpoint separates two meanings:

```json
{
  "answer": "<canonical option>",
  "reasoning_summary": "<concise, externally readable explanation>"
}
```

Only `answer` is scored. `reasoning_summary` carries compact evidence, assumptions, distinctions between plausible options, and residual uncertainty into the next round; it cannot rescue an incorrect answer.

To reduce anchoring, Stage 1 remains blind to the previous Writer checkpoint on every round and independently regenerates candidates from the public task. In round `t + 1`, only Stage 2 and the Writer can see `{answer_t, reasoning_summary_t}`. Full historical transcripts are not accumulated across rounds.

### Visibility boundary

| Component | Information it can read |
|---|---|
| Stage 1: P1/A1/C1 | Sanitized public task only |
| Stage 2: P2/A2/C2 | Public task, complete D1 packet, previous Writer checkpoint |
| Writer | Public task, fixed-order W-packet, previous Writer checkpoint |
| Online stopping policy | Task, current checkpoint, visible messages, public verifier signals, consumed budget |
| Offline scoring and labels | Reference answers, hidden tests, and offline judge data |

Before model calls, original task IDs are replaced with deterministic anonymous hashes. Identifying or leakage-prone metadata such as `source_task_id`, `base_input_count`, and `plus_input_count` is removed from the public view.

### Output validation and repair

Every node must return strict JSON. Visible output targets are derived from the role schema, while the API receives the model profile's configured output ceiling. Invalid JSON, truncation, or missing/empty required fields triggers a bounded validation-and-repair attempt with the concrete violation included in the new prompt.

The final repair attempt asks for the answer only. If successful, the runner deterministically fills non-answer fields with an explicit placeholder and records the degradation in the trajectory's `fallback` field. It never silently edits an answer. If no usable answer is returned, the node fails truthfully. Unknown token, cache, cost, or latency values remain unknown rather than being replaced with zero.

For the complete protocol and invariants, see [EXPERIMENT_ARCHITECTURE.md](EXPERIMENT_ARCHITECTURE.md).

## RoundValue stopping policy

The policy makes a decision only after a complete Writer checkpoint:

- after rounds 1–4: `STOP` or `CONTINUE`;
- after round 5: final output, with no continuation decision.

Step 2 saves the full trajectories first, then performs deterministic offline work: per-round scoring, `ΔQ/V/G` construction, fitting on Train, threshold selection on Validation, and final evaluation on Test. Reference answers and future-round outcomes are used only in this offline stage and never flow back into collection or online decisions.

By default, `λ_cost = μ_latency = 0`, so `G` represents pure quality gain. When quality ties, the threshold selector prefers fewer tokens. Quality–token and quality–latency Pareto results, paired task-level confidence intervals, Oracle regret, and Repair/Neutral/Harm/Recovery transitions are reported separately rather than compressed into a single opaque scalar.

The trajectory Oracle is a diagnostic upper bound over all five available checkpoints. It is never a deployable policy.

## Automatic single-agent baseline

Every formal run collects one independent `single_solver` observation per task using the same run-level model as the debate condition. The solver receives only the sanitized public task and has no Planner/Analyst/Critic roles, debate packets, transcript, previous checkpoint, future information, or reference answer.

It returns the same `{answer, reasoning_summary}` shape as the Writer, but only `answer` is scored. The single-agent prediction never initializes debate, debate outputs are never fed back to it, and a failure on either side is never replaced with the other side's answer.

Single-agent analysis deliberately avoids multi-round concepts: it does not construct `ΔQ/V/G`, fit RoundValue, choose a stopping threshold, define cross-round transitions, or create a trajectory Oracle. It reports accuracy, tokens, wall-clock and API latency, cost, retries, fallbacks, finish reasons, logical calls, and task-level predictions.

Because the baseline and debate share the same frozen tasks, benchmark hash, model, and run, Step 2 also produces paired outcome counts against Fixed-1, Fixed-5, RoundValue, and Oracle when available:

- both correct;
- single-agent correct / debate wrong;
- single-agent wrong / debate correct;
- both wrong.

## Supported benchmarks

Each formal benchmark is a self-contained JSON file with frozen tasks, Train/Validation/Test assignments, and embedded provenance.

| Benchmark | File | Train | Validation | Test | Total |
|---|---|---:|---:|---:|---:|
| MMLU-Pro | `benchmark/mmlu_pro/MMLU-Pro-500.json` | 300 | 100 | 100 | 500 |
| MMLU-Pro quick subset | `benchmark/mmlu_pro/MMLU-Pro-50.json` | 30 | 10 | 10 | 50 |
| HARP MCQ | `benchmark/harp/HARP-500.json` | 300 | 100 | 100 | 500 |
| HARP quick subset | `benchmark/harp/HARP-50.json` | 30 | 10 | 10 | 50 |
| LogiQA 2.0 English MRC | `benchmark/logiqa2/LogiQA-500.json` | 300 | 100 | 100 | 500 |
| LogiQA quick subset | `benchmark/logiqa2/LogiQA-50.json` | 30 | 10 | 10 | 50 |

Additional data boundaries:

- `benchmark/test/` contains repository acceptance tasks used only by `smoke`; they are excluded from training, validation, testing, and paper results.
- `benchmark/math/` contains legacy MATH-500/MATH-50 artifacts retained for historical reproduction and regression checks. They are not part of the current default experiments.
- `benchmark/craft/` contains auxiliary CRAFT research artifacts. The current experiment loader and scorer support `mmlu_pro`, `harp`, `logiqa`, and legacy `math`; CRAFT is not a main-run domain.

MMLU-Pro is deterministically sampled by `category` and `src`. HARP uses the official multiple-choice asset and is stratified by `level × subject`. LogiQA 2.0 preserves the official train/dev/test file boundaries and samples by its positive reasoning-type annotation signature. No benchmark is selected using experimental outcomes.

The three current multiple-choice domains use the same conservative scorer. A prediction is correct only when it normalizes to one unambiguous option letter and exactly matches the gold label. The scorer accepts ordinary wrappers such as `E`, `Answer: E`, `(E)`, or `[E]`, but rejects missing or multiple distinct option letters. There is no similarity fallback, numerical fallback, LLM judge, or reasoning-summary rescue. [`src/scorer.py`](src/scorer.py) is the single scoring implementation used by collection replay and analysis.

See [`benchmark/README.md`](benchmark/README.md), [`benchmark/harp/README.md`](benchmark/harp/README.md), and [`benchmark/logiqa2/README.md`](benchmark/logiqa2/README.md) for dataset-specific provenance and attribution.

## Running other benchmarks and models

Use exactly one benchmark file per run:

```bash
# Fast validation runs
roundvalue run --benchmark benchmark/mmlu_pro/MMLU-Pro-50.json \
  --smoke-run-id <SMOKE_RUN_ID>

roundvalue run --benchmark benchmark/harp/HARP-50.json \
  --smoke-run-id <SMOKE_RUN_ID>

roundvalue run --benchmark benchmark/logiqa2/LogiQA-50.json \
  --smoke-run-id <SMOKE_RUN_ID>
```

Select a non-default model with `--model-id` on both smoke and run:

```bash
roundvalue smoke --model-id gpt5_nano
roundvalue run --model-id gpt5_nano \
  --benchmark benchmark/mmlu_pro/MMLU-Pro-50.json \
  --smoke-run-id <GPT5_NANO_SMOKE_RUN_ID>

roundvalue smoke --model-id gpt4o_mini
roundvalue run --model-id gpt4o_mini \
  --benchmark benchmark/mmlu_pro/MMLU-Pro-50.json \
  --smoke-run-id <GPT4O_MINI_SMOKE_RUN_ID>
```

The current profiles in [`configs/model_config.json`](configs/model_config.json) are:

| Profile | Provider / model | Temperature | Reasoning | Output ceiling |
|---|---|---:|---|---:|
| `deepseek_flash` (default) | DeepSeek / `deepseek-v4-flash` | 0.3 | Disabled | 32,768 |
| `gpt5_nano` | OpenAI / `gpt-5-nano` | 1.0 | Medium | 32,768 |
| `gpt4o_mini` | OpenAI / `gpt-4o-mini-2024-07-18` | 0 | Disabled | 2,048 |

The configuration file is the source of truth for provider endpoints, model IDs, sampling, reasoning controls, retries, output ceilings, and price metadata. A run records the actual provider, returned model name, and inference configuration. All nodes in one run use the same model; heterogeneous role-to-model assignment is intentionally unsupported.

## Rebuilding benchmark files

Install the optional dataset dependency:

```bash
python -m pip install -e ".[benchmark-build]"
```

Then run the relevant deterministic builders in `src/` and verify every artifact:

```bash
python src/build_mmlu_pro.py
python src/build_mmlu_pro_50.py
python src/build_harp.py
python src/build_harp_50.py
python src/build_logiqa.py
python src/build_logiqa_50.py
python src/verify_real_benchmarks.py
```

HARP and LogiQA builders download missing source files from pinned revisions and verify their SHA-256 hashes. Each generated benchmark records the generator version, source revision and URL, source and record hashes, selection and split seeds, stratification method, ratios, and test task IDs. The entire benchmark document, including provenance, is frozen into each run snapshot.

## Run IDs and artifacts

New run IDs have the form:

```text
YYYYMMDDHHMM_<model>_<dataset>_<8-char-hex>
```

The timestamp uses `America/Chicago` local time. For example:

```text
202608161630_deepseek-v4-flash_MMLUPro50_a3f91c2e
```

The same ID is used under `trajectories/` and `results/` and is generated only once. Historical run directories keep their original names and are interpreted from their stored manifests rather than renamed or inferred from directory tokens.

```text
trajectories/<RUN_ID>/
  Raw task-level debate attempts, responses, Writer checkpoints,
  single-agent observations, tokens, latency, retries, and errors

results/<RUN_ID>/
  Deterministic scores, labels, policy, replay, analysis, reports,
  charts, paired comparisons, and manifests
```

`wall_clock_ms` measures real elapsed waiting time, counting parallel P/A/C requests once. `api_latency_ms` is the sum of provider service time across all attempts, including retries. Policy latency features use wall-clock time; legacy artifacts that contain only summed service time keep wall-clock latency unknown.

Legacy three-round trajectories with `final_answer` checkpoints and no `reasoning_summary` remain readable and are replayed with their original semantics. They expose only Fixed-1/2/3. New runs always use five-round-compatible `{answer, reasoning_summary}` checkpoints, and the formats are never silently mixed within a run.

## Repository layout

```text
RoundValue/
├── benchmark/                 Frozen benchmark and smoke-task JSON files
├── configs/                   Agent, model, and topology configuration
├── figure/                    Offline publication figures and source diagrams
├── results/                   Derived scoring, policy, reports, and charts
├── scripts/
│   ├── step1_smoke.py         Real-API acceptance gate
│   ├── step2_run.py           Collection and offline evaluation
│   ├── step3_visualize.py     CSV, HTML/SVG, PNG, and conclusion rendering
│   ├── step4_paper_figures.py Optional offline publication-figure utility
│   └── dev_*.py               Offline development self-checks
├── src/                       Runners, scoring, policy, storage, and builders
├── trajectories/              Raw task-level experimental evidence
├── EXPERIMENT_ARCHITECTURE.md Frozen protocol and implementation boundaries
├── pyproject.toml             Python package metadata and dependencies
└── README.md
```

Before committing experimental artifacts, inspect them for credentials, personal data, restricted model output, or anything else that should not be public. API keys should exist only in ignored local storage or environment variables.
