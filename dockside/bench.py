"""Load generator: TTFT, inter-token latency, end-to-end latency and output throughput
at fixed concurrency levels, against any OpenAI-compatible endpoint."""

from __future__ import annotations

import asyncio
import itertools
import json
import statistics
import time
from dataclasses import asdict, dataclass

import httpx


@dataclass
class LevelResult:
    concurrency: int
    requests: int
    errors: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    itl_p50_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    output_tok_per_s: float
    req_per_s: float


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


async def _one(client: httpx.AsyncClient, model: str, prompt: str, max_tokens: int):
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    t0 = time.perf_counter()
    stamps: list[float] = []
    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            await r.aread()
            return None
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if any(ch["delta"].get("content") for ch in obj.get("choices", [])):
                stamps.append(time.perf_counter())
    if not stamps:
        return None
    itl = [b - a for a, b in itertools.pairwise(stamps)]
    return stamps[0] - t0, itl, stamps[-1] - t0, len(stamps)


async def run_level(client: httpx.AsyncClient, model: str, concurrency: int, requests: int,
                    prompt_tokens: int, max_tokens: int) -> LevelResult:
    sem = asyncio.Semaphore(concurrency)
    prompt_base = "rack " * prompt_tokens  # ~1 BPE token per word on real tokenizers

    async def task(i: int):
        async with sem:
            try:
                return await _one(client, model, f"[{i}] {prompt_base}", max_tokens)
            except httpx.HTTPError:
                return None

    t0 = time.perf_counter()
    res = await asyncio.gather(*(task(i) for i in range(requests)))
    wall = time.perf_counter() - t0
    ok = [r for r in res if r]
    ttft = [r[0] * 1e3 for r in ok]
    itl = [x * 1e3 for r in ok for x in r[1]]
    e2e = [r[2] * 1e3 for r in ok]
    toks = sum(r[3] for r in ok)
    return LevelResult(
        concurrency, requests, requests - len(ok),
        round(_pct(ttft, 0.5), 2), round(_pct(ttft, 0.95), 2),
        round(statistics.median(itl), 3) if itl else float("nan"),
        round(_pct(e2e, 0.5), 2), round(_pct(e2e, 0.95), 2),
        round(toks / wall, 1), round(len(ok) / wall, 2),
    )


async def run_bench(client: httpx.AsyncClient, levels=(1, 8, 32), requests_per_level: int = 32,
                    prompt_tokens: int = 256, max_tokens: int = 64) -> list[LevelResult]:
    model = (await client.get("/v1/models")).json()["data"][0]["id"]
    # Warm-up at the highest level: first-burst connection setup and cold caches would
    # otherwise land in the measured numbers and make replays look like regressions.
    await run_level(client, model, max(levels), max(levels), prompt_tokens, 4)
    return [await run_level(client, model, c, max(c, requests_per_level), prompt_tokens, max_tokens)
            for c in levels]


def to_markdown(rows: list[LevelResult]) -> str:
    head = ("| conc | reqs | err | TTFT p50 ms | TTFT p95 ms | ITL p50 ms | E2E p50 ms | "
            "E2E p95 ms | out tok/s | req/s |\n|" + "---|" * 10)
    body = "\n".join(
        f"| {r.concurrency} | {r.requests} | {r.errors} | {r.ttft_p50_ms} | {r.ttft_p95_ms} | "
        f"{r.itl_p50_ms} | {r.e2e_p50_ms} | {r.e2e_p95_ms} | {r.output_tok_per_s} | {r.req_per_s} |"
        for r in rows
    )
    return f"{head}\n{body}"


def to_dicts(rows: list[LevelResult]) -> list[dict]:
    return [asdict(r) for r in rows]
