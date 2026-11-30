"""Step 5: offline complete-trajectory audit (the published paper's tables).

Recomputes, for every compatible stored run, the audit quantities defined in

    Zhiqi Hu. "RoundValue: A Complete-Trajectory Audit of Repair, Harm, and
    Correct-Candidate Non-Uptake in Multi-agent Reasoning." Applied and
    Computational Engineering, 268, 16-25 (2026).
    https://doi.org/10.54254/2755-2721/2026.36917

* round-level Writer accuracy R1..R5 (all tasks of a condition);
* adjacent-round correction (0 -> 1) and degradation (1 -> 0) counts;
* ever-repair among R1-wrong and ever-harm among R1-correct trajectories,
  each with a 95% Wilson score interval;
* the six mutually exclusive task-level trajectory archetypes;
* blind Stage-1 correct-candidate emergence (R2..R5) crossed with Writer
  ever-repair among R1-wrong trajectories.

This entry is fully offline.  It makes zero model/API calls, reads only
``results/<run_id>/`` and ``trajectories/<run_id>/``, and modifies neither.
Run discovery, score loading, Stage-1 candidate extraction, and the Wilson
interval are reused from ``step4_paper_figures.py`` so both utilities share
one implementation.

Run with::

    python scripts/step5_trajectory_audit.py

It prints Markdown tables and writes ``figure/trajectory_audit.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
if str(SCRIPTS_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIRECTORY))

from step4_paper_figures import (  # noqa: E402
    MAX_ROUNDS,
    PROJECT_ROOT,
    _condition_sort_key,
    _write_json,
    discover_runs,
    load_score_matrix,
    load_stage1_gold,
    wilson_ci95,
)

ARCHETYPE_ORDER = [
    "correct_throughout",
    "harmed_final_correct",
    "harmed_final_wrong",
    "repaired_final_correct",
    "repaired_final_wrong",
    "wrong_throughout",
]
ARCHETYPE_LABELS = {
    "correct_throughout": "Correct throughout",
    "harmed_final_correct": "Harmed, correct again at R5",
    "harmed_final_wrong": "Harmed, wrong at R5",
    "repaired_final_correct": "Repaired, correct at R5",
    "repaired_final_wrong": "Repaired, wrong again at R5",
    "wrong_throughout": "Wrong throughout",
}
EMERGENCE_ORDER = [
    "no_emergence_no_repair",
    "emergence_no_repair",
    "repair_no_emergence",
    "emergence_and_repair",
]


def classify_archetype(states: list[bool]) -> str:
    """Assign one complete R1..R5 correctness trajectory to its archetype."""

    later = states[1:]
    final = states[-1]
    if states[0]:
        if all(later):
            return "correct_throughout"
        return "harmed_final_correct" if final else "harmed_final_wrong"
    if not any(later):
        return "wrong_throughout"
    return "repaired_final_correct" if final else "repaired_final_wrong"


def _rate(successes: int, total: int) -> dict[str, Any]:
    interval = wilson_ci95(successes, total)
    return {
        "count": successes,
        "denominator": total,
        "percent": round(100.0 * successes / total, 4) if total else None,
        "wilson_ci95_percent": (
            [round(100.0 * interval[0], 4), round(100.0 * interval[1], 4)]
            if interval is not None
            else None
        ),
    }


def audit_run(run: dict[str, Any]) -> dict[str, Any]:
    matrix = load_score_matrix(run)
    trajectories: dict[str, list[bool]] = {}
    incomplete: list[str] = []
    for task_id, entry in sorted(matrix.items()):
        states = [entry["rounds"].get(index) for index in range(1, MAX_ROUNDS + 1)]
        if any(state is None for state in states):
            incomplete.append(task_id)
            continue
        trajectories[task_id] = [bool(state) for state in states]

    n = len(trajectories)
    if n == 0:
        raise RuntimeError(f"{run['run_id']}: no complete five-round trajectories")

    accuracy = {
        f"R{index + 1}": round(
            100.0 * sum(states[index] for states in trajectories.values()) / n, 4
        )
        for index in range(MAX_ROUNDS)
    }
    transitions = []
    for index in range(MAX_ROUNDS - 1):
        transitions.append(
            {
                "boundary": f"R{index + 1}->R{index + 2}",
                "corrections": sum(
                    (not states[index]) and states[index + 1]
                    for states in trajectories.values()
                ),
                "degradations": sum(
                    states[index] and (not states[index + 1])
                    for states in trajectories.values()
                ),
            }
        )

    r1_wrong = {task for task, states in trajectories.items() if not states[0]}
    r1_correct = set(trajectories) - r1_wrong
    repaired = {task for task in r1_wrong if any(trajectories[task][1:])}
    harmed = {task for task in r1_correct if not all(trajectories[task][1:])}

    archetypes = {name: 0 for name in ARCHETYPE_ORDER}
    for states in trajectories.values():
        archetypes[classify_archetype(states)] += 1
    if sum(archetypes.values()) != n:
        raise RuntimeError(f"{run['run_id']}: archetypes do not partition the tasks")

    stage1 = load_stage1_gold(run, r1_wrong)
    emergence = {name: 0 for name in EMERGENCE_ORDER}
    for task in r1_wrong:
        emerged = bool(stage1[task]["rounds"])
        was_repaired = task in repaired
        if emerged and was_repaired:
            emergence["emergence_and_repair"] += 1
        elif emerged:
            emergence["emergence_no_repair"] += 1
        elif was_repaired:
            emergence["repair_no_emergence"] += 1
        else:
            emergence["no_emergence_no_repair"] += 1
    if sum(emergence.values()) != len(r1_wrong):
        raise RuntimeError(f"{run['run_id']}: emergence cells do not sum to R1-wrong")

    return {
        "run_id": run["run_id"],
        "condition": f"{run['model_display']} × {run['dataset_id']}",
        "model": run["model"],
        "model_id": run["model_id"],
        "benchmark": run["benchmark"],
        "dataset_id": run["dataset_id"],
        "n_complete_trajectories": n,
        "incomplete_task_ids": incomplete,
        "round_accuracy_percent": accuracy,
        "r1_to_r5_change_pp": round(accuracy["R5"] - accuracy["R1"], 4),
        "adjacent_transitions": transitions,
        "ever_repair_given_r1_wrong": _rate(len(repaired), len(r1_wrong)),
        "ever_harm_given_r1_correct": _rate(len(harmed), len(r1_correct)),
        "archetypes": archetypes,
        "candidate_emergence_x_repair_r1_wrong": emergence,
    }


def _fmt_rate(rate: dict[str, Any]) -> str:
    if rate["percent"] is None:
        return "0 / 0 (n/a)"
    return f"{rate['count']} / {rate['denominator']} ({rate['percent']:.1f}%)"


def render_markdown(records: list[dict[str, Any]]) -> str:
    lines = [
        "### Conditional repair and harm (paper Table 1)",
        "",
        "| Condition | R1 → R5 accuracy | Ever repaired / R1 wrong | Ever harmed / R1 correct |",
        "|---|---|---|---|",
    ]
    for record in records:
        accuracy = record["round_accuracy_percent"]
        lines.append(
            f"| {record['condition']} | {accuracy['R1']:.0f}% → {accuracy['R5']:.0f}% "
            f"| {_fmt_rate(record['ever_repair_given_r1_wrong'])} "
            f"| {_fmt_rate(record['ever_harm_given_r1_correct'])} |"
        )

    lines += [
        "",
        "### Round accuracy and adjacent transitions (+corrections / −degradations)",
        "",
        "| Condition | R1 | R2 | R3 | R4 | R5 | R1→R2 | R2→R3 | R3→R4 | R4→R5 |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    for record in records:
        accuracy = record["round_accuracy_percent"]
        cells = [f"{accuracy[f'R{index}']:.0f}" for index in range(1, MAX_ROUNDS + 1)]
        cells += [
            f"+{item['corrections']} / −{item['degradations']}"
            for item in record["adjacent_transitions"]
        ]
        lines.append(f"| {record['condition']} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Trajectory archetypes (tasks per condition)",
        "",
        "| Condition | " + " | ".join(ARCHETYPE_LABELS[name] for name in ARCHETYPE_ORDER) + " |",
        "|---|" + "---:|" * len(ARCHETYPE_ORDER),
    ]
    for record in records:
        lines.append(
            f"| {record['condition']} | "
            + " | ".join(str(record["archetypes"][name]) for name in ARCHETYPE_ORDER)
            + " |"
        )

    lines += [
        "",
        "### Blind Stage-1 correct-candidate emergence × Writer ever-repair (R1-wrong tasks)",
        "",
        "| Condition | Neither | Emergence, no repair | Repair, no detected emergence | Emergence and repair |",
        "|---|---:|---:|---:|---:|",
    ]
    for record in records:
        cells = record["candidate_emergence_x_repair_r1_wrong"]
        lines.append(
            f"| {record['condition']} | "
            + " | ".join(str(cells[name]) for name in EMERGENCE_ORDER)
            + " |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--trajectories-dir", type=Path, default=PROJECT_ROOT / "trajectories"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "figure" / "trajectory_audit.json",
        help="where to write the machine-readable audit",
    )
    args = parser.parse_args(argv)

    runs, skipped = discover_runs(args.results_dir, args.trajectories_dir)
    if not runs:
        print("No compatible runs found.", file=sys.stderr)
        return 1
    runs.sort(key=_condition_sort_key)
    records = [audit_run(run) for run in runs]

    _write_json(
        args.output,
        {
            "schema_version": "1",
            "generated_by": "scripts/step5_trajectory_audit.py",
            "offline": True,
            "paper_doi": "10.54254/2755-2721/2026.36917",
            "n_conditions": len(records),
            "n_trajectories": sum(r["n_complete_trajectories"] for r in records),
            "archetype_labels": ARCHETYPE_LABELS,
            "runs_skipped": skipped,
            "conditions": records,
        },
    )
    print(render_markdown(records))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
