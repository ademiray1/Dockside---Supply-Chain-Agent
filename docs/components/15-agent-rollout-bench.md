# 15. Agent rollout benchmark (and the RL connection)

**Code:** `dockside/wms/agentbench.py` · **CLI:** `dockside bench-agent`

## Why a second benchmark

Chat benchmarks send one prompt and read one reply. Agent fleets and RL rollout
generation load a server differently: each episode is several calls in a row, each call
re-sends the growing conversation, and many episodes run concurrently. The episode, not
the request, is the unit that matters.

## What it measures (per concurrency level)

| Metric | Why |
|---|---|
| episodes/s | throughput in the unit RL and agent fleets care about |
| episode p50 / p95 seconds | what a user or a trainer waits for |
| calls per episode | cost multiplier versus a single chat request |
| generated tokens/s | decode throughput |
| peak context tokens | what one episode holds in KV cache at its longest |
| prefix hit rate | how often the router could reuse a replica's cached prefix |
| prompt tokens by turn | context growth curve |
| errors | episodes that did not end on a final answer |

A warm-up episode pair runs first.

## GRPO estimate

In GRPO, one training step samples `prompts_per_step x group_size` episodes from the
current policy (for example 64 x 8 = 512). At the measured episodes/s:

```
generation seconds per step = episodes per step / measured episodes per second
KV tokens if all concurrent  = peak context x min(episodes, concurrency)
```

Feed the KV figure into `dockside plan` / `dockside rl-split` to size the generation
nodes. These are estimates from throughput measured on this endpoint; on the simulator
they show the method, not real hardware numbers.
