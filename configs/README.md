# configs/

Three experiment configuration files. Every experiment parameter lives here.

- `agents.json`: prompts and output fields for the four Debate roles (Planner/Analyst/Critic/Writer) and the independent solver `single_solver` (`single_solver` is a baseline role, not a topology)
- `model_config.json`: providers, models, sampling, retries, prices, and key locations
- `topology.json`: the single frozen `debate` topology (the single-agent baseline needs no topology entry)

A run selects only the model; the topology and the single-agent baseline are fixed:

```text
roundvalue smoke|run --model-id deepseek_flash|gpt5_nano|gpt4o_mini
```

The default is `deepseek_flash`. The nodes, edges, packets, visibility, and five-round limit of `debate` stay frozen. Every experiment automatically collects a single-agent baseline (one independent `single_solver` logical call per task); it shares no visible information with Debate and takes part in no multi-round RoundValue concept.

After changing any configuration file, rerun smoke; otherwise the collect gate refuses to start.
