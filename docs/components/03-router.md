# 3. Router (inference gateway)

**Code:** `dockside/sim/router.py` · **Tests:** `tests/test_serving.py`

## What it is

A gateway in front of N engine replicas, in the style of llm-d's endpoint picker. Clients
see one OpenAI-compatible endpoint; the router decides which replica serves each request.
It works unchanged in front of real vLLM because it only reads the OpenAI API and the
`vllm:*` Prometheus series.

## Per-request algorithm

1. **Refresh** (cached for `scrape_ttl`, 250 ms): for each replica, `GET /health`; if
   healthy, `GET /metrics` and parse `vllm:*` series with a regex.
2. **Drop** unhealthy replicas. A rank stuck in a collective returns 503 on `/health`, so
   it leaves the pool before a request is sent to it.
3. **Score** the rest: `4 x waiting + running + 10 x KV cache usage`. Queued requests are
   the strongest signal of overload, KV usage predicts preemption.
4. **Prefix affinity:** hash the first 256 characters of the conversation. If a replica
   served that prefix before and its score is within `AFFINITY_SLACK` (2.0) of the best,
   use it: its prefix cache already holds those tokens, so prefill is cheaper. Otherwise
   take the best-scoring replica.
5. **Send and retry:** stream the request to the chosen replica. On timeout, connection
   error or any 5xx *before a byte has reached the client*, mark it, count a retry and
   pick again from the remaining replicas. After bytes have been streamed, a failure
   cannot be retried transparently, so the router only retries before the first byte.

Response headers tell clients (and the UI) what happened:
`x-dockside-replica` (who served), `x-dockside-path` (every replica tried, in order),
`x-dockside-prefix-hit` (affinity used).

## Endpoints

| Path | Purpose |
|---|---|
| `POST /v1/chat/completions` | routed chat, streaming and non-streaming |
| `GET /v1/models`, `GET /health` | passthrough / aggregate health |
| `GET /metrics` | `dockside_router_requests_total{replica}`, `dockside_router_replica_healthy{replica}`, retries, prefix hits |
| `GET /debug/replicas` | live score, health and metrics per replica |
| `GET /ui/` | the demo UI (static files) |
| `GET /scm/scenarios` | supply-chain quiz questions (demo) |
| `POST /debug/fault`, `POST /debug/policy` | forward demo controls to replicas (simulator only) |
| `/gym/*` | same-origin proxy to the warehouse gym for the UI (`GYM_URL`) |

## Design notes worth saying in an interview

* Affinity on a fixed-length prefix concentrates agent traffic: every agent episode starts
  with the same system prompt, so the hash is the same and one replica gets them until it
  is clearly busier. Production routers (llm-d, vLLM production stack) hash the prompt in
  KV-block-sized chunks and score by how many leading blocks a replica already caches,
  which spreads different conversations while keeping each one sticky.
* Retrying only before the first byte keeps responses exactly-once from the client's
  view.
* Health is pulled, not pushed, so a replica that hangs entirely is still detected.
