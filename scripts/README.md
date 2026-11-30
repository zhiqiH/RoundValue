# scripts/

The three sequential user entry points are the only experiment steps in this directory:

1. `step1_smoke.py`: small-scale real-API acceptance check
2. `step2_run.py`: the main experiment. Collects the Debate trajectories and the single-agent baseline for one dataset, then immediately runs offline scoring, labeling, policy fitting, and evaluation once collection is complete
3. `step3_visualize.py`: renders the CSV, the HTML/SVG report, the PNG charts, and the conclusion

They can also be invoked through the equivalent forwarding commands `roundvalue smoke|run|visualize`.

`dev_selfcheck.py`, `dev_model_selfcheck.py`, `dev_single_selfcheck.py`, `dev_naming_selfcheck.py`, and `dev_benchmark_selfcheck.py` are fully offline self-check tools and are not experiment steps.

Two optional, fully offline utilities are likewise not experiment steps and never call a model:

- `step4_paper_figures.py`: regenerates the figures and `figure_data.json` under `figure/` from completed runs
- `step5_trajectory_audit.py`: recomputes the complete-trajectory audit as defined in the published paper (doi:10.54254/2755-2721/2026.36917): round accuracy, adjacent-round corrections/degradations, ever-repair / ever-harm (with 95% Wilson intervals), the six trajectory archetypes, and blind Stage-1 correct-candidate emergence × Writer repair. It writes `figure/trajectory_audit.json`
