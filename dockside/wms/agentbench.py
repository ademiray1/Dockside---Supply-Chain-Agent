"""Agent rollout benchmark: the serving load an agent fleet or an RL trainer puts on vLLM.

Chat benchmarks send one prompt and read one reply. Agents and RL rollouts are different:
each episode is several model calls in a row, every call re-sends the whole conversation
(system + question + all earlier tool calls and results), and many episodes run at once.
That makes prompt tokens grow per turn, makes prefix caching matter, and makes the episode,
not the request, the unit of latency.

Per concurrency level this measures episodes/s, episode latency p50/p95, model calls per
episode, prompt tokens by turn index (context growth), peak context per episode (what one
episode holds in KV cache), generated tokens/s, prefix-affinity hit rate and errors.

GRPO estimate: one RL step generates prompts_per_step x group_size episodes. At the
measured episodes/s, generation time per step = episodes / (episodes/s). It is an
estimate from measured throughput on this endpoint, not a prediction for other hardware.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import asdict, dataclass

import httpx

from .agent import run_episode
from .pool import EnvPool
from .tasks import TASKS


@dataclass
class Level:
    concurrency: int
    episodes: int
    errors: int
    episodes_per_s: float
    episode_s_p50: float
    episode_s_p95: float
    calls_per_episode: float
    gen_tokens_per_s: float
    peak_context_tokens: int
    prefix_hit_rate: float
    prompt_tokens_by_turn: dict


def _pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(q * (len(xs) - 1)))], 4) if xs else 0.0


async def run_level(model: httpx.AsyncClient, name: str, pool: EnvPool, concurrency: int,
                    episodes: int) -> Level:
    sem = asyncio.Semaphore(concurrency)
    tids = list(TASKS)

    async def one(i: int):
        async with sem, pool.lease(10_000 + i, "eval", tids[i % len(tids)]) as env:
            return await run_episode(model, name, env)

    t0 = time.perf_counter()
    trs = await asyncio.gather(*(one(i) for i in range(episodes)))
    wall = time.perf_counter() - t0
    turns = [x for t in trs for x in t.turns]
    by_turn: dict[int, list[int]] = {}
    for x in turns:
        by_turn.setdefault(x["turn"], []).append(x.get("prompt_tokens", 0))
    return Level(
        concurrency=concurrency, episodes=len(trs),
        errors=sum(t.stop != "final" for t in trs),
        episodes_per_s=round(len(trs) / wall, 3),
        episode_s_p50=_pct([t.seconds for t in trs], 0.5),
        episode_s_p95=_pct([t.seconds for t in trs], 0.95),
        calls_per_episode=round(len(turns) / len(trs), 2),
        gen_tokens_per_s=round(sum(x.get("completion_tokens", 0) for x in turns) / wall, 1),
        peak_context_tokens=max((x.get("prompt_tokens", 0) + x.get("completion_tokens", 0) for x in turns), default=0),
        prefix_hit_rate=round(sum(x.get("prefix_hit", False) for x in turns) / (len(turns) or 1), 3),
        prompt_tokens_by_turn={k: round(statistics.mean(v)) for k, v in sorted(by_turn.items())},
    )


async def run(model_url: str, pool: EnvPool, levels: tuple[int, ...], episodes: int,
              http_timeout: float = 120) -> list[dict]:
    async with httpx.AsyncClient(base_url=model_url, timeout=http_timeout) as m:
        name = (await m.get("/v1/models")).json()["data"][0]["id"]
        await run_level(m, name, pool, 1, 2)  # warm-up
        return [asdict(await run_level(m, name, pool, c, episodes)) for c in levels]


def grpo_estimate(level: dict, prompts_per_step: int, group_size: int) -> dict:
    n = prompts_per_step * group_size
    eps = level["episodes_per_s"] or 1e-9
    return {"episodes_per_step": n, "at_concurrency": level["concurrency"],
            "generation_s_per_step": round(n / eps, 1),
            "kv_tokens_if_all_concurrent": level["peak_context_tokens"] * min(n, level["concurrency"])}
