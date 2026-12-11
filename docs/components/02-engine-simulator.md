# 2. Engine simulator (stand-in for vLLM)

**Code:** `dockside/sim/worker.py` · **Tests:** `tests/test_serving.py`, `tests/test_wms.py`

## What it is

A CPU-only FastAPI process that behaves like one vLLM engine replica from the outside. It
does **not** run a neural network. It exists so the whole stack (router, conformance,
benchmarks, failure drills, agents, evaluation) can be built and tested on a laptop or in
CI, then pointed at real vLLM unchanged.

## What it imitates

| vLLM behaviour | How the simulator does it |
|---|---|
| OpenAI API: `/v1/models`, `/v1/chat/completions` (stream and non-stream), `/health`, `/metrics` | Same paths, same JSON and SSE shapes, `usage` frames when `stream_options.include_usage` is set |
| 400 when prompt + max_tokens > max_model_len | Same check, same error text |
| Deterministic output at temperature 0 | Tokens derived from a SHA-256 of the prompt |
| Finite KV cache, continuous batching | `admit()` waits on an `asyncio.Condition` until running sequences < `max_num_seqs` and KV used + needed <= capacity; counts preemptions |
| Prefill cost, then per-token decode | `prefill_ms_per_1k x prompt_tokens`, then `decode_ms_per_token x (1 + 0.01 x running)` per token, slower as the batch grows |
| Prometheus metrics | `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc`, `vllm:num_preemptions_total`, token counters, TTFT and E2E summaries |
| Tool calling (`tools` in the request) | Asks a scripted policy (`dockside/wms/policy.py`) for the next action and returns `message.tool_calls` with `finish_reason: tool_calls`, or a final answer |

Timing and capacity come from environment variables that `dockside plan --emit env`
fills from the topology plan. `SPEED_SCALE` < 1 runs faster than real time for CI.

## Fault injection

Set at start (`FAULT`, `FAULT_AFTER`, `FAULT_REPLICA`) or at runtime (`POST /admin/fault`):

| Fault | What a real cluster shows | What the simulator does |
|---|---|---|
| `collective_timeout` | One rank stops answering inside an all-reduce; NCCL watchdog fires after the timeout; the whole TP group hangs | Logs the exact NCCL watchdog line, requests hang, `/health` returns 503 |
| `kv_oom` | `torch.OutOfMemoryError: CUDA out of memory` on a large batch | Logs the torch OOM line, returns 500 |
| `slow` | A straggler rank (thermal throttling, noisy neighbour) | Every step 5x slower |

`FAULT_REPLICA` scopes a fault to one pod when all replicas share one ConfigMap.

## Demo controls (simulator only)

* `POST /admin/fault {"fault": ...}` inject or clear a fault
* `POST /admin/policy {"policy": "expert" | "sloppy"}` switch the tool-calling policy

Never expose these in front of real vLLM; they exist for demos and tests.

## Supply-chain quiz oracle

`SCM_ORACLE=right|wrong` makes the engine answer the six inventory questions in
`dockside/scm.py` correctly or wrongly, so the golden-answer pipeline can be shown
passing and failing (see [17-supply-chain-quiz.md](17-supply-chain-quiz.md)).
