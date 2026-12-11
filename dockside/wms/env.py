"""An episode: one isolated warehouse, one task, a record of every tool call, and scoring.

The environment, not the agent, records tool calls. Scoring reads that record, so an agent
cannot claim it called a tool it never called. Two handles expose the same interface:
  LocalEnv  in-process (tests, single-machine eval)
  HttpEnv   talks to a gym service over HTTP (Compose / Kubernetes)
"""

from __future__ import annotations

import time
import uuid

import httpx

from . import data, rewards, tasks, tools


class Episode:
    def __init__(self, seed: int, split: str = "eval", task_id: str | None = None):
        if task_id is None:
            task_id = list(tasks.TASKS)[seed % len(tasks.TASKS)]
        self.id = uuid.uuid4().hex[:12]
        self.db = data.build(seed, split)
        self.before = data.snapshot(self.db)
        self.instance = tasks.instantiate(task_id, self.db, seed, split)
        self.events: list[dict] = []
        self.created = time.time()

    def info(self) -> dict:
        i = self.instance
        return {"episode_id": self.id, "task_id": i.task_id, "seed": i.seed, "split": i.split,
                "prompt": i.prompt, "system": tasks.SYSTEM_PROMPT, "tools": tools.TOOL_SCHEMAS}

    def call(self, name: str, arguments: dict) -> dict:
        t0 = time.perf_counter()
        out = tools.call(self.db, name, arguments)
        self.events.append({"name": name, "arguments": arguments, "output": out,
                            "latency_s": round(time.perf_counter() - t0, 6)})
        return out

    def score(self, answer: str) -> dict:
        res = rewards.score(self.instance.golden, self.instance.prompt, self.events, answer,
                            self.before, data.snapshot(self.db))
        return {**res, "golden": self.instance.golden.to_dict()}


class LocalEnv:
    def __init__(self, seed: int, split: str = "eval", task_id: str | None = None):
        self.ep = Episode(seed, split, task_id)
        self.info = self.ep.info()

    async def call(self, name: str, arguments: dict) -> dict:
        return self.ep.call(name, arguments)

    async def score(self, answer: str) -> dict:
        return self.ep.score(answer)

    async def close(self) -> None:
        pass


class HttpEnv:
    def __init__(self, client: httpx.AsyncClient, info: dict):
        self.client, self.info = client, info
        self.eid = info["episode_id"]

    @classmethod
    async def open(cls, client: httpx.AsyncClient, seed: int, split: str, task_id: str | None) -> HttpEnv:
        r = await client.post("/episodes", json={"seed": seed, "split": split, "task_id": task_id})
        r.raise_for_status()
        return cls(client, r.json())

    async def call(self, name: str, arguments: dict) -> dict:
        r = await self.client.post(f"/episodes/{self.eid}/call", json={"name": name, "arguments": arguments})
        r.raise_for_status()
        return r.json()

    async def score(self, answer: str) -> dict:
        r = await self.client.post(f"/episodes/{self.eid}/score", json={"answer": answer})
        r.raise_for_status()
        return r.json()

    async def close(self) -> None:
        await self.client.delete(f"/episodes/{self.eid}")
