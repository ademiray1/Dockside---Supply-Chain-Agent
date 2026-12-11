import asyncio
import contextlib
import json

from dockside.conformance import run_conformance
from dockside.sim import router as router_mod
from dockside.sim import worker

from .conftest import asgi_client, fast_cfg


async def test_engine_passes_conformance(engine):
    results = await run_conformance(engine)
    assert all(r.passed for r in results), [r for r in results if not r.passed]


async def test_router_passes_conformance_and_spreads_load(fleet):
    client, r = fleet
    results = await run_conformance(client)
    assert all(x.passed for x in results), [x for x in results if not x.passed]
    assert r.counts["w0"] > 0 and r.counts["w1"] > 0


async def test_stream_frames_and_usage(engine):
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stream": True,
            "stream_options": {"include_usage": True}}
    frames = []
    async with engine.stream("POST", "/v1/chat/completions", json=body) as r:
        async for line in r.aiter_lines():
            if line.startswith("data: "):
                frames.append(line[6:])
    assert frames[-1] == "[DONE]"
    last = json.loads(frames[-2])
    assert last["usage"]["completion_tokens"] == 5
    assert len(frames) == 5 + 2


async def test_prefix_affinity_routes_same_prefix_to_same_replica(fleet):
    client, _ = fleet
    body = {"messages": [{"role": "system", "content": "shared system prompt " * 20},
                         {"role": "user", "content": "q"}], "max_tokens": 2}
    seen = {(await client.post("/v1/chat/completions", json=body)).headers["x-dockside-replica"]
            for _ in range(5)}
    assert len(seen) == 1


async def test_kv_capacity_queues_instead_of_failing():
    cfg = fast_cfg(kv_capacity_tokens=300, max_model_len=256, decode_ms_per_token=20,
                   speed_scale=1.0)
    app = worker.build_app(cfg)
    async with asgi_client(app) as c:
        body = {"messages": [{"role": "user", "content": "x" * 400}], "max_tokens": 50}
        rs = await asyncio.gather(*(c.post("/v1/chat/completions", json=body) for _ in range(4)))
        assert all(r.status_code == 200 for r in rs)
        m = (await c.get("/metrics")).text
        assert "vllm:num_preemptions_total" in m
        assert app.state.st.preemptions > 0


async def test_router_fails_over_when_a_replica_ooms():
    bad = asgi_client(worker.build_app(fast_cfg(replica_id="bad", fault="kv_oom")), "http://bad")
    good = asgi_client(worker.build_app(fast_cfg(replica_id="good")), "http://good")
    r = router_mod.Router({"bad": bad, "good": good}, scrape_ttl=0.0)
    async with asgi_client(router_mod.build_app(r)) as c:
        body = {"messages": [{"role": "user", "content": "q"}], "max_tokens": 2}
        rs = [await c.post("/v1/chat/completions", json=body) for _ in range(6)]
    assert all(x.status_code == 200 and x.headers["x-dockside-replica"] == "good" for x in rs)
    assert r.retries > 0


async def test_collective_timeout_marks_replica_unhealthy():
    app = worker.build_app(fast_cfg(fault="collective_timeout", fault_after=0))
    async with asgi_client(app) as c:
        body = {"messages": [{"role": "user", "content": "q"}], "max_tokens": 2}
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(c.post("/v1/chat/completions", json=body), 0.3)
        assert (await c.get("/health")).status_code == 503


def test_fault_replica_scopes_fault_to_one_pod(monkeypatch):
    monkeypatch.setenv("FAULT", "kv_oom")
    monkeypatch.setenv("FAULT_REPLICA", "engine-1")
    monkeypatch.setenv("REPLICA_ID", "engine-0")
    assert worker.EngineConfig.from_env().fault == "none"
    monkeypatch.setenv("REPLICA_ID", "engine-1")
    assert worker.EngineConfig.from_env().fault == "kv_oom"
