# 4. Day0 conformance and the chat benchmark

**Code:** `dockside/conformance.py`, `dockside/bench.py` · **CLI:** `dockside validate`, `dockside bench`

## Conformance: "can I trust this endpoint?"

Eight independent checks against any OpenAI-compatible endpoint (simulator, router, real
`vllm serve` on new hardware). Each returns a result instead of raising, so one failure
never hides the others.

| Check | Passes when |
|---|---|
| `health` | `GET /health` is 200 |
| `models` | `/v1/models` lists the model being tested |
| `chat` | non-streaming reply has role `assistant`, content, and `usage` adds up (`total = prompt + completion`) |
| `stream` | SSE `text/event-stream`, every frame is a `chat.completion.chunk`, content arrives, a usage frame is sent when requested, ends with `data: [DONE]` |
| `context_limit` | a prompt 3x `max_model_len` gets **400**, not a 500 or a hang |
| `concurrency` | 16 simultaneous requests all return 200 (and, behind the router, which replicas served them) |
| `deterministic` | two identical temperature-0 requests return identical text |
| `metrics` | `/metrics` exposes the required `vllm:*` series (running, waiting, KV usage, token counters) |

"Day0" means the day new hardware or a new driver lands: these are the first things a
customer or evaluator checks before running any real workload.

## Benchmark: "how fast, under how much load?"

Streams requests at fixed concurrency levels (default 1, 8, 32) and measures from the
client side:

* **TTFT** (time to first token) p50 / p95: queueing + prefill. What a user feels first.
* **ITL** (inter-token latency) p50: time between streamed tokens. Decode speed.
* **E2E** p50 / p95: whole request.
* **Output tokens/s** and **requests/s**: throughput.

A warm-up pass at the highest level runs first, so connection setup and cold caches do
not land in the measured numbers (without it, replays varied up to 44%; with it, within
6%).

Watch out: through `kubectl port-forward` the ITL figure is not trustworthy, because the
tunnel buffers streamed chunks. Benchmark from inside the cluster for clean ITL.
