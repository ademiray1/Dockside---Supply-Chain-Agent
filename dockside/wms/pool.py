"""Environment pool: lease isolated episodes across one or more gym units.

Parallel evaluation needs many environments at once, and they must not share state. A
pool unit is one gym process (one container or pod) with a fixed number of episode slots.

    async with pool.lease(seed, split, task_id) as env:
        trajectory = await run_episode(model, name, env)

lease() waits on a condition variable until some unit has a free slot, picks the least
loaded unit, opens an episode there and always closes it afterwards, even on errors. If a
unit answers 429 (full, e.g. shared with another evaluator) it is skipped for a moment.
With no URLs the pool runs episodes in-process (LocalEnv), which is how tests and a laptop
run work.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx

from .env import HttpEnv, LocalEnv


@dataclass
class Unit:
    name: str
    capacity: int
    client: httpx.AsyncClient | None = None
    in_use: int = 0
    leases: int = 0
    peak: int = 0
    cooldown_until: float = 0.0


@dataclass
class PoolStats:
    leases: int = 0
    waited: int = 0
    wait_s: float = 0.0
    rejected: int = 0
    units: dict = field(default_factory=dict)


class EnvPool:
    def __init__(self, urls: list[str] | None = None, capacity_per_unit: int = 8, timeout: float = 30):
        if urls:
            self.units = [Unit(u, capacity_per_unit, httpx.AsyncClient(base_url=u, timeout=timeout))
                          for u in urls]
        else:
            self.units = [Unit("local", capacity_per_unit)]
        self.cond = asyncio.Condition()
        self.stats = PoolStats()

    def _free(self) -> list[Unit]:
        now = time.monotonic()
        return [u for u in self.units if u.in_use < u.capacity and u.cooldown_until <= now]

    async def _acquire(self) -> Unit:
        t0 = time.perf_counter()
        waited = False
        async with self.cond:
            while not self._free():
                waited = True
                with contextlib.suppress(TimeoutError):  # re-check cooled-down units
                    await asyncio.wait_for(self.cond.wait(), timeout=0.5)
            u = min(self._free(), key=lambda x: x.in_use / x.capacity)
            u.in_use += 1
            u.leases += 1
            u.peak = max(u.peak, u.in_use)
        self.stats.leases += 1
        if waited:
            self.stats.waited += 1
            self.stats.wait_s += time.perf_counter() - t0
        return u

    async def _release(self, u: Unit) -> None:
        async with self.cond:
            u.in_use -= 1
            self.cond.notify_all()

    @asynccontextmanager
    async def lease(self, seed: int, split: str = "eval", task_id: str | None = None):
        while True:
            u = await self._acquire()
            try:
                env = (LocalEnv(seed, split, task_id) if u.client is None
                       else await HttpEnv.open(u.client, seed, split, task_id))
                break
            except httpx.HTTPStatusError as e:
                await self._release(u)
                if e.response.status_code != 429:
                    raise
                self.stats.rejected += 1
                u.cooldown_until = time.monotonic() + 0.5
        try:
            yield env
        finally:
            try:
                await env.close()
            finally:
                await self._release(u)

    def summary(self) -> dict:
        s = self.stats
        return {"leases": s.leases, "waited": s.waited, "wait_s": round(s.wait_s, 3),
                "rejected_429": s.rejected,
                "units": {u.name: {"capacity": u.capacity, "leases": u.leases, "peak_in_use": u.peak}
                          for u in self.units}}

    async def aclose(self) -> None:
        for u in self.units:
            if u.client:
                await u.client.aclose()
