# 5. Diagnosis and failure drills

**Code:** `dockside/diagnose.py`, fault injection in `dockside/sim/worker.py` ·
**CLI:** `dockside diagnose --logs <file> [--metrics <file>]` · **Configs:** `configs/fault-*.yaml`

## What it is

Rules that turn raw logs and metrics into a named cause and concrete next steps. The
signatures are the real ones from multinode GPU serving, so the same rules work on
`kubectl logs` from a GPU cluster.

| Finding | Signature | Next steps it gives |
|---|---|---|
| `nccl_collective_timeout` (critical) | `[Rank N] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=..., OpType=ALLREDUCE` | find the rank with the lowest SeqNum (it fell behind); rerun with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET` to see which NIC/transport each rank chose; move TP inside a node; check for a straggler before raising the timeout |
| `cuda_oom` (critical) | `torch.OutOfMemoryError` / `CUDA out of memory` | lower `--gpu-memory-utilization`, `--max-num-seqs` or `--max-model-len`; raise TP; recompute with `dockside plan` |
| `context_too_long` (info) | `maximum context length is N tokens` | client error, expected 400, not an engine fault |
| `ray_placement` (critical) | placement group / resources cannot be satisfied | check every worker joined the Ray head and requests the right GPU count |
| KV pressure (from metrics) | high `vllm:gpu_cache_usage_perc`, rising preemptions | reduce concurrency or context, add replicas |
| dead replicas | router reports unhealthy | restart group, check the fault above |

## Drills

Each drill injects a real-looking failure and proves the system degrades gracefully:

1. **NCCL hang** (`configs/fault-collective-timeout.yaml`): one replica hangs in an
   all-reduce. The router times out on it once, marks it unhealthy and fails over; its
   `/health` 503 makes Kubernetes' liveness probe restart it; `dockside diagnose` on the
   previous container's logs names the NCCL timeout. Verified on Compose and on a local
   k3s cluster (restart count went to 1, conformance stayed 8/8).
2. **CUDA OOM** (`configs/fault-kv-oom.yaml`): one replica returns 500; the router retries
   on the other replica before any byte reaches the client; diagnosis names the OOM.
3. **Live from the UI:** "Break a replica" buttons inject either fault at runtime.

## Why it matters

At multinode scale the common failures are not code bugs but a stuck rank, a wrong NIC, a
memory budget off by a few GiB. Reproducing them on CPU means the runbook and the
remediation text can be tested in CI instead of discovered at 2 a.m. on a GPU cluster.
