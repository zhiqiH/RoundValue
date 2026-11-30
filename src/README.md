# src/

Low-level implementation and shared orchestration, organized as flat modules.

- Runtime modules: `config_loader`, `provider`, `debate_runner`, `single_runner` (the automatic single-agent baseline), `single_analysis` (baseline aggregation and paired diagnostics), `scorer`, `policy`, `pipeline`, and others
- Build/verification tools: `build_mmlu_pro.py`, `build_mmlu_pro_50.py`, `build_harp.py`, `build_harp_50.py`, `build_logiqa.py`, `build_logiqa_50.py`, `build_real_benchmarks.py` (legacy MATH), `build_math50.py` (legacy MATH), `benchmark_build_utils.py` (deterministic sampling/provenance helpers shared by the newer benchmarks), `verify_real_benchmarks.py`
- `roundvalue_cli.py`: forwards the `roundvalue` console command to the three step entry points

The normal experiment workflow does not run the files here directly (the build/verification tools are the exception).
