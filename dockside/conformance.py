"""Day0 conformance: the checks an evaluator should see pass before trusting an endpoint.

Runs against anything that speaks the OpenAI-compatible API: the simulator, the router,
or a real `vllm serve` on new hardware. Each check is independent and returns a result
instead of raising, so one failure does not hide the others in the report.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass

import httpx

REQUIRED_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:gpu_cache_usage_perc",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    seconds: float


Check = Callable[[httpx.AsyncClient, str], Awaitable[str]]


async def _model(client: httpx.AsyncClient) -> tuple[str, int | None]:
    r = await client.get("/v1/models")
    r.raise_for_status()
    d = r.json()["data"][0]
    return d["id"], d.get("max_model_len")


def _chat(model: str, prompt: str, max_tokens: int = 16, stream: bool = False) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


async def check_health(c: httpx.AsyncClient, model: str) -> str:
    r = await c.get("/health")
    assert r.status_code == 200, f"/health returned {r.status_code}"
    return "healthy"


async def check_models(c: httpx.AsyncClient, model: str) -> str:
    r = await c.get("/v1/models")
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["data"]]
    assert model in ids, ids
    return f"serving {ids}"


async def check_chat(c: httpx.AsyncClient, model: str) -> str:
    r = await c.post("/v1/chat/completions", json=_chat(model, "Say hello to the rack."))
    assert r.status_code == 200, r.text
    d = r.json()
    msg = d["choices"][0]["message"]
    assert msg["role"] == "assistant" and msg["content"], d
    u = d["usage"]
    assert u["completion_tokens"] > 0 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    return f"{u['completion_tokens']} tokens"


async def check_stream(c: httpx.AsyncClient, model: str) -> str:
    frames, done, usage, text = 0, False, None, []
    async with c.stream("POST", "/v1/chat/completions",
                        json=_chat(model, "Stream a short answer.", stream=True)) as r:
        assert r.status_code == 200, await r.aread()
        assert r.headers["content-type"].startswith("text/event-stream")
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                done = True
                break
            obj = json.loads(payload)
            assert obj["object"] == "chat.completion.chunk"
            frames += 1
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                text.append(ch["delta"].get("content") or "")
    assert done, "stream ended without data: [DONE]"
    assert "".join(text), "no content streamed"
    assert usage, "include_usage requested but no usage frame"
    return f"{frames} frames, [DONE] seen"


async def check_context_limit(c: httpx.AsyncClient, model: str) -> str:
    _, max_len = await _model(c)
    max_len = max_len or 131072
    r = await c.post("/v1/chat/completions",
                     json=_chat(model, "x " * (max_len * 3), max_tokens=16))
    assert r.status_code == 400, f"expected 400 for over-long prompt, got {r.status_code}"
    return f"over-long prompt rejected with 400 (max_model_len={max_len})"


async def check_concurrency(c: httpx.AsyncClient, model: str, n: int = 16) -> str:
    rs = await asyncio.gather(*(c.post("/v1/chat/completions",
                                       json=_chat(model, f"request {i}", 8)) for i in range(n)))
    bad = [r.status_code for r in rs if r.status_code != 200]
    assert not bad, f"{len(bad)}/{n} failed: {bad}"
    replicas = {r.headers.get("x-dockside-replica") for r in rs} - {None}
    return f"{n} concurrent ok" + (f" across {sorted(replicas)}" if replicas else "")


async def check_deterministic(c: httpx.AsyncClient, model: str) -> str:
    body = _chat(model, "Determinism probe: list three fabric terms.", 12)
    a, b = [(await c.post("/v1/chat/completions", json=body)).json() for _ in range(2)]
    ta, tb = (x["choices"][0]["message"]["content"] for x in (a, b))
    assert ta == tb, "temperature=0 produced different outputs"
    return "temperature=0 reproducible"


async def check_metrics(c: httpx.AsyncClient, model: str) -> str:
    r = await c.get("/metrics")
    assert r.status_code == 200
    missing = [m for m in REQUIRED_METRICS if m not in r.text]
    if missing and "dockside_router" in r.text:
        return "router endpoint: engine metrics are scraped per replica (see /debug/replicas)"
    assert not missing, f"missing metrics: {missing}"
    return f"{len(REQUIRED_METRICS)} required vllm:* series present"


CHECKS: dict[str, Check] = {
    "health": check_health,
    "models": check_models,
    "chat": check_chat,
    "stream": check_stream,
    "context_limit": check_context_limit,
    "concurrency": check_concurrency,
    "deterministic": check_deterministic,
    "metrics": check_metrics,
}


async def run_conformance(client: httpx.AsyncClient, skip: tuple[str, ...] = ()) -> list[CheckResult]:
    try:
        model, _ = await _model(client)
    except Exception as e:
        return [CheckResult("models", False, f"cannot list models: {e!r}", 0.0)]
    out = []
    for name, fn in CHECKS.items():
        if name in skip:
            continue
        t0 = time.perf_counter()
        try:
            detail, ok = await fn(client, model), True
        except AssertionError as e:
            detail, ok = str(e) or "assertion failed", False
        except Exception as e:
            detail, ok = f"{type(e).__name__}: {e}", False
        out.append(CheckResult(name, ok, detail, round(time.perf_counter() - t0, 3)))
    return out


def results_to_dicts(results: list[CheckResult]) -> list[dict]:
    return [asdict(r) for r in results]
