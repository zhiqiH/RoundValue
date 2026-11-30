# trajectories/

Raw model evidence saved by `step2_run`. For every task it stores both the Debate trajectory (every API call attempt, node outputs, Writer checkpoints, tokens, latency, retries, and errors) and the independent single-agent baseline observation.

- Directory name: `YYYYMMDDHHMM_<model>_<dataset>_<hex>` (paired exactly with the results directory of the same name)
- These are raw records; later offline stages never write back to them
- `results/` can be rebuilt entirely from here (rerun step3)
