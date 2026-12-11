from __future__ import annotations

import httpx
import pytest

from dockside.sim import router as router_mod
from dockside.sim import worker


def fast_cfg(**kw) -> worker.EngineConfig:
    base = dict(decode_ms_per_token=1.0, prefill_ms_per_1k=1.0, speed_scale=0.1,
                max_model_len=4096, kv_capacity_tokens=100_000)
    base.update(kw)
    return worker.EngineConfig(**base)


def asgi_client(app, base: str = "http://t") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base, timeout=5)


@pytest.fixture
async def engine():
    async with asgi_client(worker.build_app(fast_cfg())) as c:
        yield c


@pytest.fixture
async def fleet():
    """Router in front of two in-process engines."""
    workers = {
        "w0": asgi_client(worker.build_app(fast_cfg(replica_id="w0")), "http://w0"),
        "w1": asgi_client(worker.build_app(fast_cfg(replica_id="w1")), "http://w1"),
    }
    r = router_mod.Router(workers, scrape_ttl=0.0)
    async with asgi_client(router_mod.build_app(r)) as c:
        yield c, r
    for w in workers.values():
        await w.aclose()
