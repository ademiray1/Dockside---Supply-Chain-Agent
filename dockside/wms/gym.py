"""Gym service: isolated warehouse episodes over HTTP.

  GET    /health                 liveness + episodes in use / capacity
  GET    /tasks                  task ids and one example prompt each
  GET    /tools                  OpenAI tool schemas
  POST   /episodes               {seed, split, task_id?} -> episode info (prompt, tools, system)
  POST   /episodes/{id}/call     {name, arguments} -> tool output (recorded by the gym)
  POST   /episodes/{id}/score    {answer} -> reward, checks, grounding (uses the gym's record)
  DELETE /episodes/{id}          release
  POST   /demo/episode           {task_id, seed} -> run the agent against MODEL_URL (UI demo)

Each episode owns a private in-memory SQLite database, so parallel rollouts never see each
other's writes. MAX_EPISODES caps concurrent episodes per gym unit; past that it answers
429 and the pool (pool.py) waits for a free slot or another unit.
"""

from __future__ import annotations

import logging
import os
import sys

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import tasks, tools
from .env import Episode, LocalEnv

log = logging.getLogger("dockside.gym")


class NewEpisode(BaseModel):
    seed: int = 0
    split: str = "eval"
    task_id: str | None = None


class ToolCall(BaseModel):
    name: str
    arguments: dict = {}


class Answer(BaseModel):
    answer: str = ""


class Demo(BaseModel):
    task_id: str | None = None
    seed: int = 0
    split: str = "eval"


def build_app(max_episodes: int | None = None, model_url: str | None = None) -> FastAPI:
    cap = max_episodes or int(os.environ.get("MAX_EPISODES", "64"))
    model_url = model_url or os.environ.get("MODEL_URL", "http://router:8080")
    eps: dict[str, Episode] = {}
    app = FastAPI(title="dockside warehouse gym")

    def get(eid: str) -> Episode:
        if eid not in eps:
            raise HTTPException(404, f"no episode {eid}")
        return eps[eid]

    @app.get("/health")
    async def health():
        return {"status": "ok", "episodes": len(eps), "capacity": cap}

    @app.get("/tasks")
    async def list_tasks():
        out = []
        for tid in tasks.TASKS:
            ep = Episode(0, "eval", tid)
            out.append({"task_id": tid, "write": tasks.TASKS[tid].write, "example": ep.instance.prompt})
        return out

    @app.get("/tools")
    async def list_tools():
        return tools.TOOL_SCHEMAS

    @app.post("/episodes")
    async def new_episode(req: NewEpisode):
        if req.split not in tasks.VARIANT:
            raise HTTPException(400, "split must be train or eval")
        if req.task_id and req.task_id not in tasks.TASKS:
            raise HTTPException(400, f"unknown task {req.task_id!r}")
        if len(eps) >= cap:
            raise HTTPException(429, f"gym at capacity ({cap} episodes)")
        ep = Episode(req.seed, req.split, req.task_id)
        eps[ep.id] = ep
        return ep.info()

    @app.post("/episodes/{eid}/call")
    async def call(eid: str, req: ToolCall):
        return get(eid).call(req.name, req.arguments)

    @app.post("/episodes/{eid}/score")
    async def score(eid: str, req: Answer):
        return get(eid).score(req.answer)

    @app.delete("/episodes/{eid}")
    async def close(eid: str):
        eps.pop(eid, None)
        return {"closed": eid}

    @app.post("/demo/episode")
    async def demo(req: Demo):
        from .agent import run_episode

        env = LocalEnv(req.seed, req.split, req.task_id)
        async with httpx.AsyncClient(base_url=model_url, timeout=120) as c:
            model = (await c.get("/v1/models")).json()["data"][0]["id"]
            tr = await run_episode(c, model, env)
        return tr.to_dict()

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(build_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8090)))


if __name__ == "__main__":
    main()
