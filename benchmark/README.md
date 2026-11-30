# benchmark/

Frozen benchmark data used by the experiments. Each dataset is a self-contained JSON file.

- `mmlu_pro/`: the current main benchmark (the full MMLU-Pro-500 set, split 300/100/100, and the MMLU-Pro-50 subset, split 30/10/10, for quick validation)
- `harp/`: the HARP competition-math multiple-choice benchmark (full HARP-500 set 300/100/100, HARP-50 subset 30/10/10)
- `logiqa2/`: the LogiQA 2.0 English MRC logical-reasoning benchmark (full LogiQA-500 set 300/100/100, LogiQA-50 subset 30/10/10)
- `math/`: legacy math datasets (MATH-500 / MATH-50), kept only for traceability and regression checks
- `test/`: repository-local acceptance tasks, used only by smoke and never part of paper results

Every dataset file carries its own train/validation/test split and embedded provenance. Do not edit these files by hand. The main set and subset of each benchmark are rebuilt deterministically from a pinned official revision by the corresponding builder (HARP: `src/build_harp.py` / `src/build_harp_50.py`; LogiQA: `src/build_logiqa.py` / `src/build_logiqa_50.py`), and verified afterwards with `python src/verify_real_benchmarks.py`. The upstream sources and licenses of HARP and LogiQA 2.0 are described in the README of each directory.
