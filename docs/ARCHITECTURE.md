# Dockside architecture

Dockside is a reference kit for **serving, evaluating and stress-testing a warehouse AI
agent on rack-scale inference**. It has two halves that meet at one OpenAI-compatible
endpoint:

* **Serving half:** plan how a model runs on a rack, deploy replicas behind a
  cache-aware router, prove the endpoint conforms, benchmark it, break it on purpose and
  diagnose it, reproduce every run.
* **Agent half:** a synthetic warehouse (gym) an operator agent acts on through tools,
  verifiable rewards and a grounding checker, a pool for parallel episodes, eval runs
  with a promote/discard gate, training-data export with a contamination guard, Langfuse
  export, and a rollout benchmark that measures the load agents and RL put on serving.

Everything runs on a laptop with CPU simulators, and every serving piece runs unchanged
against real vLLM.

## Component map

```mermaid
flowchart LR
  subgraph Agent["Agent half"]
    EV[Eval runner<br/>evaluate.py] --> POOL[Env pool<br/>pool.py]
    POOL --> GYM[Warehouse gym<br/>gym.py · data · tools · tasks]
    AG[Operator agent<br/>agent.py] -- tool calls --> GYM
    GYM --> RW[Reward + grounding<br/>rewards.py · grounding.py]
    EV --> ART[(runs/eval-*<br/>trajectories · analysis · decision)]
    ART --> SFT[SFT export +<br/>contamination guard]
    ART --> LF[Langfuse export<br/>+ judge]
    BA[Rollout bench<br/>agentbench.py] --> AG
  end
  subgraph Serving["Serving half"]
    R[Router<br/>health · score · prefix affinity · retry] --> W0[Replica 0]
    R --> W1[Replica 1]
    W0 -. same API .- V[Real vLLM on GPUs]
    PL[Planner<br/>TP/PP · KV · LWS] --> DEP[Compose / Kubernetes]
    CONF[Conformance] --> R
    BEN[Chat bench] --> R
    DIAG[Diagnose] -. logs .- W0
    RUNS[Runs · replay · pins] --> PL
  end
  AG -- chat + tools --> R
  UI[Demo UI /ui] --> R
```

## Lifecycles

### A. One chat request
client -> router refreshes health and `vllm:*` metrics (cached 250 ms) -> drops unhealthy
replicas -> scores `4·waiting + running + 10·KV usage` -> prefers the replica that owns
the prompt prefix if not clearly busier -> streams to it -> on timeout/5xx before the
first byte, retries another replica -> response headers name the replica and the path.

### B. One agent episode
pool leases a slot on a gym unit -> gym builds a private SQLite warehouse for (seed,
split) and instantiates the task -> agent sends system rules + question + tool schemas to
the router -> model returns tool calls -> agent runs them on the gym (gym records each
call) and appends results -> repeat until a final answer or 6 turns -> gym scores:
database end state or golden answer, AND grounding gates -> episode closed, slot freed.

### C. One evaluation run
tasks x seeds x rollouts -> concurrent episodes (semaphore) through the pool -> each
trajectory scored (+ judge) -> `analysis.json` -> gates and optional baseline ->
`decision.json` promote/discard -> CLI exit code blocks CI on discard.

### D. Data generation to the next model
eval on the **train** split -> `sft-export` keeps only correct, grounded, final-answer
train episodes -> `contamination` proves no ID, prompt or near-duplicate overlaps the eval
runs -> fine-tune elsewhere -> evaluate the new model on **eval** with `--baseline`.

### E. Failure drill
fault injected (NCCL hang / CUDA OOM) -> router fails over (timeout or 5xx) -> `/health`
503 -> readiness removes, liveness restarts the pod -> `diagnose` on logs names the cause
and next steps.

## Data contracts

| Contract | Shape |
|---|---|
| Model API | OpenAI chat completions: `messages`, `tools`, `tool_choice`, `stream`, `stream_options.include_usage`; replies with `message.tool_calls` or `content`, `usage` |
| Engine metrics | Prometheus `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc`, `vllm:num_preemptions_total`, token counters, TTFT/E2E summaries |
| Router headers | `x-dockside-replica`, `x-dockside-path`, `x-dockside-prefix-hit` |
| Gym API | `POST /episodes`, `POST /episodes/{id}/call`, `POST /episodes/{id}/score`, `DELETE /episodes/{id}` |
| Score | `{reward, correct, checks{...}, grounding{pass, score, fails[], claimed_ids, unsupported_ids, tool_calls, tool_errors}, answer, golden}` |
| Eval run | `runs/<id>/config.json, trajectories.jsonl, analysis.json, decision.json, report.md` |
| Serving run | `runs/<id>/config.yaml, manifest.json, plan.json, sim.env, results.json, report.md` |
| SFT | OpenAI fine-tuning JSONL: `{"messages": [...], "tools": [...], "metadata": {...}}` |
| Langfuse | ingestion events `trace-create`, `generation-create`, `span-create`, `score-create`; dataset items; dataset run items |

## Design principles

1. **Same contract, swappable implementation.** Simulator and vLLM share the API and
   metric names; `LocalEnv` and `HttpEnv` share an interface; the heuristic and LLM judge
   share a signature. Tests exercise the exact production code path.
2. **Score outcomes, not words.** Write tasks are checked on the database; every claim is
   checked against tool evidence; a lucky guess scores 0.
3. **The environment keeps the record.** The gym logs tool calls itself, so scoring cannot
   be fooled by an agent's own account.
4. **Isolation by construction.** One SQLite database per episode; pods addressed by
   stable names; slots always released.
5. **Never invent numbers.** Unpublished hardware figures stay `None`; estimates are
   labelled as estimates; simulated results are labelled simulated.
6. **Reproducible by default.** Seeds, config hashes, image digests, artifacts per run,
   replay and compare.
7. **Fail loudly in CI.** Discard decisions, contamination, unpinned images and failed
   conformance all exit non-zero.

## Repository layout

```
dockside/
  planner.py k8s.py           plan a rack, render LeaderWorkerSet
  conformance.py bench.py     Day0 checks, chat benchmark
  diagnose.py runs.py pins.py diagnosis, reproducible runs, digest pinning
  scm.py                      single-turn supply-chain quiz workload
  cli.py                      `dockside` command
  sim/worker.py router.py gym.py   container entry points (ROLE=worker|router|gym)
  wms/                        warehouse agent half (see docs/components/08-15)
  ui/                         demo UI served by the router
deploy/k8s/base, overlays/cpu-sim, overlays/gpu-vllm
configs/                      run configs (happy path, fault drills, real vLLM)
tests/                        99 tests: planner, serving, ops, quiz, warehouse agent
docs/                         this file, components/, GLOSSARY.md
workshop/LAB.md               hands-on lab
```

## What is real and what is simulated

| Real (runs as described) | Simulated or not yet done |
|---|---|
| Planner math, router, conformance, benchmarks, diagnosis rules, runs/replay/pins | Engine replicas are CPU simulators, not neural networks |
| Warehouse gym, tools, tasks, rewards, grounding, pool, eval artifacts and gates, SFT export, contamination guard | Agent "model" in simulator mode is a scripted policy (expert or sloppy) |
| Compose and local Kubernetes (k3s) deployments, failover, liveness restart | Langfuse push is tested against a mock server, not a live Langfuse |
| Langfuse payloads and API calls (mocked transport), heuristic judge | LLM judge needs a real judge endpoint |
| Everything works against real vLLM / any OpenAI-compatible endpoint via `--url` | Not run on a multinode GPU cluster; GPU overlay is rendered, not applied; no fine-tuning is performed in this repo |
