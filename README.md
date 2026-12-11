# Dockside

**Serve a warehouse AI agent on rack-scale inference, and prove it works.**

![Dockside demo: a planner question through the router, six scored questions, a grounded agent episode and a sloppy one caught by the grounding gates, the eval loop, and a replica failover](docs/dockside-demo.gif)

*The live demo UI, recorded against the Docker Compose stack (about 40 seconds): a request through the router, six questions scored against golden answers, an operator agent episode that passes, one that is caught guessing, the eval and training-data loop, and a replica failover.*

Dockside is a reference kit for running an LLM-powered operator agent on a multinode
inference fleet, and for checking that it answers correctly before anyone trusts it.
It covers both halves of the job:

- **Serving:** size a model across GPUs, route traffic over replicas with cache-aware
  routing and failover, check the endpoint against an OpenAI-compatible conformance
  suite, benchmark it, inject real failure modes (NCCL collective timeouts, CUDA out of
  memory) and diagnose them from logs, and reproduce every run from stored config and
  pinned images.
- **The agent:** a synthetic warehouse management system the agent acts on through
  tools. Rewards are checked against the database, not the wording of the answer. A
  grounding checker fails any answer that cites facts no tool returned. Evaluation runs
  pass through a promote/discard gate, training data is exported behind a leakage guard,
  and traces go to Langfuse.

Everything runs on a laptop with CPU simulators. The same serving and evaluation code
points at a real vLLM or any OpenAI-compatible endpoint with `--url`.

> **Status:** simulator-only. The model replicas are CPU stand-ins and the agent's
> "model" in simulator mode is a scripted policy. The GPU deployment is rendered and
> validated but has not been applied to a GPU cluster. All data is synthetic.

## Architecture

![Dockside architecture: the agent and evaluation half on top sends chat and tool traffic to the serving half below, which routes it across engine replicas](docs/architecture.drawio.png)

*Editable source: [docs/architecture.drawio](docs/architecture.drawio) (open it in [draw.io](https://app.diagrams.net)).*

<sub>Logos are trademarks of their respective owners; icons are from [Simple Icons](https://simpleicons.org) (CC0).</sub>

## Quick start

Requires Python 3.12+ with [uv](https://docs.astral.sh/uv/), and Docker for the stack.

```bash
uv sync
uv run pytest -q                                   # 99 tests, no Docker needed
docker compose up -d --build                       # two engine replicas, router, warehouse gym
# open http://localhost:8080/ui/                   # live demo
uv run dockside agent --gym http://localhost:8090 --task rebalance_ecom --seed 0
uv run dockside eval  --gym http://localhost:8090 --seeds 0-9
```

Kubernetes (any cluster: kind, k3s, Rancher Desktop):

```bash
docker build -t dockside-sim:dev .
kubectl apply -k deploy/k8s/overlays/cpu-sim      # engines, router, gym, conformance and agent-eval Jobs
kubectl -n dockside logs job/agent-eval
```

## What happens, step by step

| Stage | Question it answers | Command |
|---|---|---|
| Plan | How should this model sit on this rack? | `dockside plan` |
| Deploy | Replicas and router on Compose or Kubernetes | `docker compose`, `kubectl apply -k` |
| Conform | Does the endpoint behave like an OpenAI-compatible vLLM? (8 checks) | `dockside validate` |
| Act | Agent question -> tool calls -> answer | `dockside agent` |
| Score | Database end state, golden answer and grounding, per episode | built into the gym |
| Gate | Does a candidate model beat the baseline on every task? | `dockside eval --baseline` |
| Learn | Correct train-split episodes -> SFT data, with no leakage | `dockside sft-export`, `dockside contamination` |
| Trace | Traces, scores and golden datasets in Langfuse | `dockside langfuse --push` |
| Load | Episodes/s, context growth, GRPO generation sizing | `dockside bench-agent`, `dockside bench` |
| Break | NCCL hang or CUDA OOM: failover, then restart | fault drills and UI buttons |
| Diagnose | Logs and metrics -> named cause and next steps | `dockside diagnose` |
| Replay | Rerun a stored run and diff the numbers | `dockside replay` |

## Results (simulator, this repository)

| Measurement | Result |
|---|---|
| Unit tests | 99 passed |
| Agent eval, grounded policy, 6 tasks x 10 seeds | 60/60 pass, **PROMOTE** |
| Agent eval, tool-less guessing policy, with baseline | 0/60, **DISCARD**: every task regressed; grounding failures `no_tool_evidence` (60) and `unsupported_id` (50) |
| Training data from 120 train-split episodes | 110 train and 10 validation records; contamination checks pass on all four gates |
| Langfuse export for one eval run | 708 ingestion events and 60 golden dataset items |
| Agent rollout benchmark | prompt tokens grow about 169 -> 947 over four turns; prefix-cache hit rate 86-100% |
| Conformance through the router | 8/8 |
| Kubernetes (local cluster) | conformance and agent-eval Jobs complete; agent episodes split across both gym pods |
| Fault drills | NCCL hang and CUDA OOM: the router fails over and answers stay correct |

Timings come from the simulator. They show the method, not hardware performance.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Component map, five lifecycles, data contracts, design principles, real vs simulated |
| [docs/components/](docs/components/) | One page per component: what it does, how it works, its interfaces and limits |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | Serving, evaluation and warehouse terms |
| [workshop/LAB.md](workshop/LAB.md) | Hands-on lab: serving (part 1) and the agent (part 2) |

## Command reference

| Command | Purpose |
|---|---|
| `dockside plan`, `rl-split` | Tensor/pipeline layouts, KV budget, `vllm serve` arguments, LeaderWorkerSet; RL train/generation split |
| `dockside validate`, `bench` | Conformance suite; TTFT, inter-token latency and throughput |
| `dockside run`, `replay`, `pins` | Reproducible pipeline runs; rerun and diff; digest pinning |
| `dockside diagnose` | Logs and metrics -> cause and remediation |
| `dockside scm` | Single-turn inventory quiz with golden answers |
| `dockside agent` | One agent episode, every turn printed |
| `dockside eval`, `eval-compare` | Evaluation run with artifacts and promote gate; compare two runs |
| `dockside sft-export`, `contamination` | Training data from good train episodes; leakage check |
| `dockside langfuse` | Langfuse bundle, or `--push` to a Langfuse project |
| `dockside bench-agent` | Agent rollout load test and GRPO generation estimate |

Point any command at a real endpoint with `--url http://<host>:8000`.

## Repository layout

```
dockside/           Python package: planner, conformance, bench, diagnose, runs, pins
  sim/              engine simulator, router, gym service (one image, three roles)
  wms/              warehouse gym, tools, tasks, rewards, grounding, evaluation, export
  ui/               demo UI served by the router
deploy/k8s/         Kustomize base, CPU-simulator overlay, GPU vLLM overlay (rendered in CI)
configs/            run configurations, including the fault drills
docs/               architecture, component guides, glossary
tests/              unit and integration tests
workshop/           hands-on lab
```

## Limits and next steps

- Engine replicas are CPU simulators. Real latency and throughput need a real model on
  real hardware, via `--url`.
- The GPU overlay has not been applied to a GPU cluster.
- Langfuse export is tested against a mock server, not a live Langfuse instance.
- The LLM judge needs a judge endpoint. The default judge is a heuristic stand-in.
- The repository does not fine-tune models. It produces the data and the gate.

## License

MIT. See [LICENSE](LICENSE).
