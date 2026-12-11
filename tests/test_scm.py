from __future__ import annotations

from dockside import scm
from dockside.sim import worker

from .conftest import asgi_client, fast_cfg


def test_golden_answers_are_computed_from_data():
    g = {s.id: s.golden for s in scm.build_scenarios()}
    assert g["stockout_first"] == "SKU-107"          # 320 on hand / 80 per day = 4 days
    assert g["reorder_point"] == str(100 * 10 + 200)  # demand * lead time + safety
    assert g["order_up_to"] == str(21 * 80 + 160 - 320 - 800)
    assert g["will_stock_out"] == "SKU-103,SKU-107"
    assert g["late_po_days_short"] == "5"             # arrives day 10, cover 5 days


def test_extract_answer():
    assert scm.extract_answer("blah ANSWER: SKU-103, SKU-107.") == "SKU-103,SKU-107"
    assert scm.extract_answer("no idea") == ""


async def test_scm_eval_passes_with_right_oracle_and_fails_with_wrong_one():
    for mode, expect_all in (("right", True), ("wrong", False)):
        app = worker.build_app(fast_cfg(scm_oracle=mode))
        async with asgi_client(app) as c:
            res = await scm.run_scm(c, repeat=2)
        assert len(res) == 12
        assert all(r.ok for r in res) is expect_all
        assert res[0].prompt_tokens > 250  # long shared prefix


async def test_admin_fault_injects_and_heals():
    async with asgi_client(worker.build_app(fast_cfg())) as c:
        body = scm.build_scenarios()[0].prompt()
        req = {"messages": [{"role": "user", "content": body}], "max_tokens": 4}
        assert (await c.post("/v1/chat/completions", json=req)).status_code == 200
        assert (await c.post("/admin/fault", json={"fault": "kv_oom"})).status_code == 200
        assert (await c.post("/v1/chat/completions", json=req)).status_code == 500
        await c.post("/admin/fault", json={"fault": "collective_timeout"})
        assert (await c.get("/health")).status_code == 503
        await c.post("/admin/fault", json={"fault": "none"})
        assert (await c.get("/health")).status_code == 200
        assert (await c.post("/admin/fault", json={"fault": "bogus"})).status_code == 400
