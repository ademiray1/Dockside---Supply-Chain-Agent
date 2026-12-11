"""Inference gateway in the style of llm-d's endpoint picker.

Sits in front of N engine replicas (simulated or real vLLM) and, per request:
  1. drops replicas whose /health fails (a rank stuck in a collective shows up here first),
  2. scores the rest from their own Prometheus metrics: queue depth, running batch, KV usage,
  3. prefers the replica that last served the same prompt prefix (prefix-cache affinity)
     unless it is clearly busier than the best alternative,
  4. retries on another replica when the chosen one times out or returns 5xx before any
     bytes were streamed to the client.

Works unchanged against real vLLM: it only reads the OpenAI API and vllm:* metrics.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

log = logging.getLogger("dockside.router")
METRIC_RE = re.compile(r"^(vllm:[a-z_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", re.M)
PREFIX_CHARS = 256
AFFINITY_SLACK = 2.0


@dataclass
class Replica:
    name: str
    client: httpx.AsyncClient
    healthy: bool = True
    metrics: dict[str, float] = field(default_factory=dict)
    scraped_at: float = 0.0

    @property
    def score(self) -> float:
        m = self.metrics
        return (
            4 * m.get("vllm:num_requests_waiting", 0)
            + m.get("vllm:num_requests_running", 0)
            + 10 * m.get("vllm:gpu_cache_usage_perc", 0)
        )


class Router:
    def __init__(self, replicas: dict[str, httpx.AsyncClient], scrape_ttl: float = 0.25):
        self.replicas = {n: Replica(n, c) for n, c in replicas.items()}
        self.scrape_ttl = scrape_ttl
        self.prefix_owner: OrderedDict[str, str] = OrderedDict()
        self.counts: Counter[str] = Counter()
        self.retries = 0
        self.prefix_hits = 0

    async def _refresh(self, r: Replica) -> None:
        if time.monotonic() - r.scraped_at < self.scrape_ttl:
            return
        try:
            h = await r.client.get("/health", timeout=2.0)
            r.healthy = h.status_code == 200
            if r.healthy:
                txt = (await r.client.get("/metrics", timeout=2.0)).text
                r.metrics = {k: float(v) for k, v in METRIC_RE.findall(txt)}
        except httpx.HTTPError:
            r.healthy = False
        r.scraped_at = time.monotonic()

    async def refresh(self) -> None:
        await asyncio.gather(*(self._refresh(r) for r in self.replicas.values()))

    def pick(self, prefix_key: str, exclude: set[str]) -> Replica:
        live = [r for r in self.replicas.values() if r.healthy and r.name not in exclude]
        if not live:
            raise HTTPException(503, "no healthy replicas")
        best = min(live, key=lambda r: (r.score, self.counts[r.name]))
        owner = self.replicas.get(self.prefix_owner.get(prefix_key, ""))
        if owner in live and owner.score <= best.score + AFFINITY_SLACK:
            self.prefix_hits += 1
            return owner
        return best

    def remember(self, prefix_key: str, name: str) -> None:
        self.prefix_owner[prefix_key] = name
        self.prefix_owner.move_to_end(prefix_key)
        while len(self.prefix_owner) > 10_000:
            self.prefix_owner.popitem(last=False)


def prefix_key(body: dict) -> str:
    text = "\n".join(m.get("content") or "" for m in body.get("messages", []))
    return hashlib.sha1(text[:PREFIX_CHARS].encode()).hexdigest()


def build_app(router: Router | None = None) -> FastAPI:
    if router is None:
        urls = [u.strip() for u in os.environ.get("REPLICA_URLS", "").split(",") if u.strip()]
        timeout = float(os.environ.get("UPSTREAM_TIMEOUT", "30"))
        router = Router({
            u.split("//")[-1].split(":")[0]: httpx.AsyncClient(base_url=u, timeout=timeout)
            for u in urls
        })
    app = FastAPI(title="dockside router")
    app.state.router = router
    ui_dir = Path(__file__).resolve().parents[1] / "ui"
    if ui_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=ui_dir, html=True), name="ui")

    @app.get("/health")
    async def health():
        await router.refresh()
        live = [n for n, r in router.replicas.items() if r.healthy]
        return JSONResponse({"status": "ok" if live else "unhealthy", "healthy": live},
                            200 if live else 503)

    @app.get("/v1/models")
    async def models():
        await router.refresh()
        for r in router.replicas.values():
            if r.healthy:
                return (await r.client.get("/v1/models")).json()
        raise HTTPException(503, "no healthy replicas")

    @app.get("/debug/replicas")
    async def debug():
        await router.refresh()
        return {n: {"healthy": r.healthy, "score": r.score, "routed": router.counts[n],
                    "metrics": r.metrics} for n, r in router.replicas.items()}

    @app.get("/scm/scenarios")
    async def scenarios():
        from .. import scm

        return [{"id": s.id, "question": s.question, "golden": s.golden, "prompt": s.prompt()}
                for s in scm.build_scenarios()]

    @app.post("/debug/fault")
    async def fault(request: Request):
        """Demo control: forward a fault injection to one engine replica (simulator only)."""
        body = await request.json()
        r = router.replicas.get(body.get("replica", ""))
        if r is None:
            raise HTTPException(404, f"unknown replica {body.get('replica')!r}")
        resp = await r.client.post("/admin/fault", json={"fault": body.get("fault", "none")})
        r.scraped_at = 0.0
        return JSONResponse(resp.json(), resp.status_code)

    gym_url = os.environ.get("GYM_URL")

    @app.api_route("/gym/{path:path}", methods=["GET", "POST", "DELETE"])
    async def gym_proxy(path: str, request: Request):
        """Demo convenience: lets the UI (served here) reach the warehouse gym same-origin."""
        if not gym_url:
            raise HTTPException(404, "GYM_URL not set")
        async with httpx.AsyncClient(base_url=gym_url, timeout=120) as c:
            r = await c.request(request.method, "/" + path, content=await request.body(),
                                headers={"content-type": "application/json"})
        return PlainTextResponse(r.content, r.status_code, media_type=r.headers.get("content-type"))

    @app.post("/debug/policy")
    async def policy(request: Request):
        """Demo control: set the simulated model's tool-calling policy on every replica."""
        body = await request.json()
        out = {}
        for n, r in router.replicas.items():
            resp = await r.client.post("/admin/policy", json={"policy": body.get("policy", "expert")})
            out[n] = resp.json()
        return out

    @app.get("/")
    async def root():
        return RedirectResponse("/ui/")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        key = prefix_key(body)
        tried: set[str] = set()
        await router.refresh()
        path: list[str] = []
        hits_before = router.prefix_hits
        while True:
            r = router.pick(key, tried)
            tried.add(r.name)
            path.append(r.name)
            req = r.client.build_request("POST", "/v1/chat/completions", json=body)
            try:
                resp = await r.client.send(req, stream=True)
            except httpx.TimeoutException:
                log.warning("replica %s timed out; marking unhealthy and retrying", r.name)
                r.healthy, r.scraped_at = False, time.monotonic()
                router.retries += 1
                continue
            except httpx.HTTPError as e:
                log.warning("replica %s unreachable (%s); retrying", r.name, e)
                r.healthy, r.scraped_at = False, time.monotonic()
                router.retries += 1
                continue
            if resp.status_code >= 500:
                await resp.aclose()
                log.warning("replica %s returned %s; retrying", r.name, resp.status_code)
                router.retries += 1
                continue
            router.counts[r.name] += 1
            router.remember(key, r.name)
            headers = {"x-dockside-replica": r.name, "x-dockside-path": ",".join(path),
                       "x-dockside-prefix-hit": str(router.prefix_hits > hits_before).lower()}
            if resp.status_code != 200 or not body.get("stream"):
                content = await resp.aread()
                await resp.aclose()
                return PlainTextResponse(content, resp.status_code, headers=headers,
                                         media_type=resp.headers.get("content-type"))

            async def relay(resp=resp):
                try:
                    async for chunk in resp.aiter_raw():
                        yield chunk
                finally:
                    await resp.aclose()

            return StreamingResponse(relay(), media_type="text/event-stream", headers=headers)

    @app.get("/metrics")
    async def metrics():
        lines = ["# TYPE dockside_router_requests_total counter"]
        lines += [f'dockside_router_requests_total{{replica="{n}"}} {router.counts[n]}'
                  for n in router.replicas]
        lines += ["# TYPE dockside_router_replica_healthy gauge"]
        lines += [f'dockside_router_replica_healthy{{replica="{n}"}} {int(r.healthy)}'
                  for n, r in router.replicas.items()]
        lines += [f"dockside_router_retries_total {router.retries}",
                  f"dockside_router_prefix_hits_total {router.prefix_hits}"]
        return PlainTextResponse("\n".join(lines) + "\n")

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(build_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))


if __name__ == "__main__":
    main()
