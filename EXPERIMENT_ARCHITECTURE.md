# RoundValue Experiment Architecture (Frozen)

## 1. Scope and first principles

This repository is the executable part of the paper's experiments. It does not hold the manuscript, submission figures, or bibliography. The object of study is: under a **fixed communication topology**, once a round has completed, is one more full round of Debate worth running? Configurations, benchmarks, trajectories, and results are all JSON. There is no fake provider, no fabricated result, and no simulated run logic.

A run may output `STOP` or `CONTINUE` only after a complete Writer checkpoint, for at most five rounds: it may continue after rounds 1–4, and round 5 is the final round.

## 2. One frozen Debate round

```text
P1 / A1 / C1 in parallel
      │ (task only; blind to the previous Writer checkpoint across rounds)
      ▼
D1 = deterministic JSON packet [P1, A1, C1]
      ├───────────────┬───────────────┐
      ▼               ▼               ▼
     P2              A2              C2       (parallel; read the full D1 + previous Writer checkpoint)
      \               │               /
       └── W-packet = [P1,A1,C1,P2,A2,C2] ──► Writer ──► {answer, reasoning_summary}
```

`P/A/C/W` denote Planner, Analyst, Critic, and Writer. `D1` and `W-packet` are deterministic JSON aggregation nodes: they are not agents, make no model request, and change neither tokens nor cost. The Writer sees the six role outputs in a fixed order and emits two semantically separate fields: `answer` is the only scorable answer, and `reasoning_summary` is a compact, externally readable summary of the reasoning that serves only as cross-round communication evidence and is not scored. The round-`t` checkpoint `{answer_t, reasoning_summary_t}` becomes visible as `previous_writer_checkpoint` only to Stage 2 (P2/A2/C2) and the Writer of round `t+1`. Across rounds, Stage 1 (P1/A1/C1) still reads only the current task and independently regenerates candidates; Stage 2 then treats the checkpoint as a previous proposal that must be re-verified against the current Stage-1 packet. Apart from this compact checkpoint, no full historical transcript is accumulated or passed on.

A round always has exactly 7 logical model calls: `P1,A1,C1,P2,A2,C2,W`. Network retries and format-repair retries are auxiliary API attempts; they are stored in full in the trajectory and accumulated separately, and they do not change the number of logical calls per round. Format repair is bounded (`format_retries` in `agents.json`): the concrete violation is fed back to the model and the same node is resampled. Fields are never silently rewritten, and once the retries are exhausted the node fails truthfully. P/A/C run in parallel within a stage, Stage 2 must wait for the complete D1, and the Writer must wait for the complete W-packet. Roles, edges, visibility, order, and the maximum number of rounds cannot change during a run.

## 3. Visibility and leakage prevention

| Location | Information it can read |
|---|---|
| P1/A1/C1 | Public task statement only; across rounds it cannot see the previous Writer checkpoint or the historical transcript |
| P2/A2/C2 | Public task statement, previous Writer checkpoint (answer + reasoning_summary), complete D1 |
| Writer | Public task statement, previous Writer checkpoint, complete W-packet |
| Online stopping policy | Task, current answer, visible messages, public verifier, consumed budget |
| Offline scoring/labels | Reference answers, hidden tests, and offline judge (must not flow back online) |

Every role must return strict JSON. A node's visible output budget is derived from the role's output_schema and always acts as the prompt-level visible output target. The output limit sent to the API is the model profile's `max_output_tokens`, a wide safety ceiling (`32768` for DeepSeek and GPT-5-nano, `2048` for GPT-4o-mini), and it is never narrowed dynamically according to the schema (for reasoning models the wire cap also counts hidden reasoning tokens, so a wide safety ceiling is a necessary constraint). Invalid JSON, `finish_reason=length` truncation, and missing or empty fields are detected and trigger a validation-and-repair retry that carries the concrete violation; every attempt is recorded, and the visible budget (the prompt-level target) of each non-final repair is halved step by step. The last repair is a deterministic **answer-only fallback**: the model is asked for the final answer only, and the runner fills the remaining fields with self-describing placeholders and records the degradation in the trajectory's `fallback` field. When the Writer falls back, `answer` is always the real answer given by the model and `reasoning_summary` is an explicit placeholder. A field's `max_length` is a soft prompt-level target: models cannot count characters reliably, so a small overrun is not treated as a fatal error and is not silently trimmed. If the fallback still yields no usable answer, the node fails truthfully; there is no silent correction. Unknown tokens, cache counts, costs, and latency stay unknown and must not be filled with zero.

The `task_id` visible to agents is a deterministic anonymous hash of the original ID. `public_metadata` drops information such as `source_task_id` and `base_input_count`/`plus_input_count` that could identify a specific upstream item or reveal the size of hidden tests. For MMLU-Pro, the question and all options are embedded in the public `prompt`, while `answer_index`, `reference_answer`, the original ID, and the full labels are kept only in on-disk records and offline scoring.

## 4. Implementation boundaries

```text
benchmark/mmlu_pro/MMLU-Pro-500.json   Main experiment benchmark (300/100/100), provenance embedded
benchmark/mmlu_pro/MMLU-Pro-50.json    Stratified validation subset of MMLU-Pro-500 (30/10/10), provenance embedded
benchmark/harp/HARP-500.json           HARP MCQ main set (300/100/100), provenance embedded
benchmark/harp/HARP-50.json            Stratified validation subset of HARP-500 (30/10/10), provenance embedded
benchmark/logiqa2/LogiQA-500.json      LogiQA 2.0 English MRC (300/100/100), provenance embedded
benchmark/logiqa2/LogiQA-50.json       Validation subset of LogiQA-500 (30/10/10), provenance embedded
benchmark/math/MATH-500.json           Legacy math benchmark, kept only for traceability and regression checks
benchmark/math/MATH-50.json            Legacy MATH-500 subset, kept only for traceability and regression checks
benchmark/test/                   Independent repository acceptance tasks; not drawn from the main benchmarks and not used for paper results
configs/                          agents.json, model_config.json, topology.json
scripts/step1_smoke.py            The three sequential user entry points (dev_*.py are fully offline self-checks)
scripts/step2_run.py
scripts/step3_visualize.py
pyproject.toml                    Runtime dependency management + registration of the roundvalue console command
src/                              Flat modules + shared pipeline orchestration + benchmark build/verification tools
src/roundvalue_cli.py             Equivalent forwarding of roundvalue subcommands to the three step entry points
trajectories/YYYYMMDDHHMM_<model>_<dataset>_<hex>/  Task-level Debate calls, checkpoints, and single-agent observations
results/YYYYMMDDHHMM_<model>_<dataset>_<hex>/       Aggregate metrics, confidence intervals, policy reports, and manifest
.secret/model_key.json            Local keys, never committed
```

The three configuration files are validated together. `agents.json` fixes the prompts and fields of the four Debate roles and adds the independent `single_solver` role (a baseline role, not a topology). `topology.json` describes only the frozen `debate` topology; there are no other selectable topologies. `model_config.json` defines three profiles: `deepseek_flash` (default), `gpt5_nano`, and `gpt4o_mini`. A run selects only the model (`roundvalue smoke|run --model-id <id>`), and all nodes in a run, as well as the single-agent baseline, use the same model (heterogeneous role-model assignment is not implemented). The topology is always the approved Debate flow, and the single-agent baseline is collected automatically by every experiment. Any config or source change forces the acceptance check to be rerun through the hashes and the smoke gate. DeepSeek defaults to `deepseek-v4-flash`, `temperature: 0.3`, `reasoning.enabled=false`, and `max_output_tokens: 32768`; because DeepSeek V4 defaults to thinking mode, the adapter sends an explicit `thinking: {"type":"disabled"}` and no `reasoning_effort`. `gpt5_nano` uses the official `gpt-5-nano` (default snapshot `gpt-5-nano-2025-08-07`), Chat Completions, `reasoning_effort: "medium"`, `temperature: 1` (the model accepts only the default value), and `max_completion_tokens`, and does not send DeepSeek's `thinking` toggle. `gpt4o_mini` uses the pinned snapshot `gpt-4o-mini-2024-07-18`, Chat Completions, `temperature: 0`, `reasoning.enabled=false` (neither `reasoning_effort` nor `thinking` is sent), and `max_completion_tokens: 2048`.

The formal benchmarks are multiple-choice dataset files from three families: MMLU-Pro-500/50, HARP-500/50, and LogiQA-500/50 (LogiQA 2.0 English MRC, neither v1 nor the NLI conversion). Apart from LogiQA, which strictly preserves the official train/dev/test file boundaries, each file is split deterministically at a uniform 60/20/20 ratio, with the remainder assigned to Test (500 → 300/100/100, 50 → 30/10/10). MMLU-Pro is selected deterministically with stratification by category/src, HARP by level x subject, and LogiQA by reasoning-type annotation signature; nothing is filtered by any experimental result. Scoring compares only the conservatively normalized canonical option letter with the gold letter, and `src/scorer.py` is the single source of scoring (`mmlu_pro`, `harp`, and `logiqa` share the same MC scorer). Each run selects exactly one dataset through `--benchmark <dataset json>`, and Train/Validation/Test are never mixed across datasets. The `provenance` field embedded in each dataset file freezes the source revision, upstream verification information, original record hashes, selection and split seeds, ratios, and every test task ID. At collection time the whole file (including provenance) enters the run's benchmark snapshot.

## 5. Experiment pipeline

1. `step1_smoke.py`: runs the independent repository acceptance tasks against the real API, with one Debate round plus one single-agent baseline per task. It verifies the keys, configuration, DAG, Writer JSON, scoring, expected scores, and persistence. The step stops as soon as any component fails on any task, and smoke data never enters paper results.
2. `step2_run.py`: selects a single dataset file with `--benchmark`. After verifying that smoke passed, it freezes Train/Validation/Test within that dataset only, by original `task_id`, and collects up to five rounds of Debate trajectory plus one single-agent baseline per task. Once everything has completed, the same command continues fully offline: scoring, building ΔQ/V/G, fitting on Train, selecting the threshold on Validation, evaluating on Test, aggregating the single-agent baseline, and computing paired counts. The artifacts in `results/` can still be rebuilt from trajectories alone, and analysis is skipped if collection is incomplete.
3. `step3_visualize.py`: reads only `results/` and renders the CSV, the HTML/SVG report, 5 PNG charts, and a short conclusion. The single-agent baseline appears in the same tables and charts as the Debate baselines.

`roundvalue smoke|run|visualize` are equivalent forwarding commands for these three entry points. Their arguments, gates, and exit codes are identical and they do not constitute an additional experiment step; the `python scripts/step*_*.py` form is unchanged.

Every run saves configuration snapshots and hashes, benchmark source and hashes, Git state, a source snapshot, the command line, model response names, API attempts, checkpoints, scores, features, labels, and aggregate results. A provider may still vary even at temperature zero, so uncertainty is reported through task-level trajectories and paired bootstrap, and token-level determinism is not claimed.

Historical artifacts are handled with their historical semantics and are not silently migrated. Old three-round answer-only trajectories (checkpoint field `final_answer`, no `reasoning_summary`) can still be scored and replayed offline and produce only the Fixed-1/2/3 comparison; no reasoning summary is fabricated for them. Checkpoints of new runs are always `answer + reasoning_summary`. The old and new formats meet only in the compatibility read layer and are never mixed within one run.

## 6. Minimum evidence for the paper's conclusions

Compare Fixed-1/2/3/4/5, task-only, RoundValue, and the trajectory Oracle. By default `λ_cost=μ_latency=0`, so the value function `G` is pure quality gain and threshold selection breaks ties by fewer tokens only when quality is equal. Quality–cost and quality–latency Pareto fronts, task-level paired confidence intervals, Oracle regret, and Repair/Neutral/Harm/Recovery are reported as independent coordinates. The Oracle covers all five checkpoints; it only measures the attainable upper bound and the regret, and it is never deployable.

## 7. Automatic single-agent baseline (not a topology)

Every formal experiment automatically collects one independent single-agent baseline for each benchmark task: one `single_solver` node, with no Planner/Analyst/Critic, no Stage 1/2, no debate packet, no historical transcript, no previous checkpoint, no future information, and no reference answer. It uses the same run-level model as Debate, sees only the sanitized public task, and returns `{answer, reasoning_summary}` under a neutral prompt. Only `answer` is scored; `reasoning_summary` cannot rescue an incorrect option and does not expose hidden chain-of-thought. Format validation, bounded repair, and the answer-only fallback follow the project's existing principles; every attempt is recorded and counted toward resources, and the number of logical calls stays at one per task (normally 50 for 50 tasks, with explicitly recorded repairs/retries counted separately). The baseline is a parallel sibling observation of the Debate trajectory within the task record. It is never represented as `round = 0`, never enters the checkpoint history, and never constructs a previous Writer state. It is causally independent of Debate: the single-agent answer does not initialize Debate, Debate output is not fed back to the single agent, and a failure on either side is recorded truthfully and never substituted by the other.

The baseline's analysis deliberately constructs no multi-round concept: it does not build `ΔQ/V/G`, fit RoundValue, select a stopping threshold, make continuation decisions, define Repair/Harm/Recovery transitions, or construct a trajectory Oracle. It reports only overall and per-split accuracy, input/output/total tokens, wall-clock and API latency, cost, retries, fallback counts, the finish-reason distribution, the number of logical calls, and task-level predictions and correctness. The main table and main figure place Single-Agent alongside Fixed-1/2/3/4/5, RoundValue, and Oracle.

## 8. Integrated single-agent paired diagnostics

Because Single-Agent and Debate come from the same run (same model, same benchmark hash, same frozen tasks and splits), the offline analysis produces paired task counts directly, with no separate comparison command and no separate run: for Single-Agent vs Fixed-1, Fixed-5, RoundValue (when defined), and Oracle (when defined), it computes `both_correct`, `single_correct_debate_wrong`, `single_wrong_debate_correct`, and `both_wrong`. These counts do not use the Repair/Harm naming, to avoid confusion with the existing cross-round transition semantics. Single-Agent being better than, equal to, or worse than Debate are all legitimate conclusions; the implementation performs no tuning or leniency in favor of Debate, and it implements no additional conditions such as self-consistency or majority vote.
