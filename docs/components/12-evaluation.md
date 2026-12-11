# 12. Evaluation runs, artifacts and the promote gate

**Code:** `dockside/wms/evaluate.py` · **CLI:** `dockside eval`, `dockside eval-compare`

## Flow

1. Expand the job list: tasks x seeds x rollouts.
2. Run episodes concurrently (semaphore = `--concurrency`), each on a leased environment.
3. Score each one (environment-side reward + grounding), optionally judge it.
4. Write the artifacts, analyse, decide.

**Live** evaluation (calls the model) is separate from **offline** analysis (analyse,
compare, Langfuse export, SFT export), so a saved run can be re-analysed, compared or
exported later without calling the model again.

## Artifact contract: `runs/<run_id>/`

| File | Content |
|---|---|
| `config.json` | model URL, gym units, tasks, seeds, split, rollouts, concurrency, judge, pool summary, baseline |
| `trajectories.jsonl` | one line per episode: full messages, per-turn timing/tokens/replica/path, tool calls, score, judge |
| `analysis.json` | metrics overall and per task |
| `decision.json` | promote or discard, every failed gate, the gates used |
| `report.md` | readable summary table |

## Metrics (`analysis.json`)

`pass_rate` (mean reward), `correct_rate`, `grounding_fail_rate`, `tool_error_rate` (failed
calls / calls), `mean_turns`, `mean_tool_calls`, episode latency p50/p95,
`tokens_per_episode`, `prefix_hit_rate`; plus grounding fail codes, stop reasons, which
replicas served, mean prompt tokens by turn index (context growth), judge means.

## Promote gate (`decision.json`)

| Gate | Default |
|---|---|
| `min_pass_rate` | 0.90 |
| `max_grounding_fail_rate` | 0.05 |
| `max_tool_error_rate` | 0.10 |
| `max_task_regression` vs `--baseline` run | 0.05 per task |

Any failed gate -> `discard` with the reason; the CLI exits 1, so CI can block a model,
prompt or policy change. The per-task regression gate matters because an overall average
can hide one task collapsing.

`dockside eval-compare A B` prints pass rate per task for two runs and the delta.
