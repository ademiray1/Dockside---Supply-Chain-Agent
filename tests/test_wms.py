from __future__ import annotations

import asyncio

import pytest

from dockside.sim import router as router_mod
from dockside.sim import worker
from dockside.wms import data, grounding, tasks, tools
from dockside.wms.agent import run_episode
from dockside.wms.env import Episode, LocalEnv

from .conftest import asgi_client, fast_cfg


def test_generator_is_deterministic_and_splits_are_disjoint():
    a, b = data.snapshot(data.build(3)), data.snapshot(data.build(3))
    assert a == b

    def ids(split):
        return {r["line_id"] for s in range(50) for r in data.snapshot(data.build(s, split))["shipment_lines"]}

    assert not ids("train") & ids("eval")


def test_tools_return_errors_not_exceptions():
    db = data.build(0)
    assert "error" in tools.call(db, "nope", {})
    assert "error" in tools.call(db, "get_item_inventory", {"bad": 1})
    assert "error" in tools.call(db, "move_allocation", {"from_line_id": "SL-1", "to_line_id": "SL-2", "qty": 1})


def _short_with_donor(call):
    for short in call("list_short_lines", {})["lines"]:
        for d in call("list_allocations", {"item_id": short["item_id"]})["lines"]:
            if d["line_id"] != short["line_id"]:
                return short, d
    raise AssertionError("no short line with a donor")


def test_move_allocation_enforces_invariants():
    db = data.build(0)
    short, other = _short_with_donor(lambda n, a: tools.call(db, n, a))
    too_many = short["qty_short"] + 1000
    assert "error" in tools.call(db, "move_allocation", {"from_line_id": other["line_id"],
                                                         "to_line_id": short["line_id"], "qty": too_many})


@pytest.mark.parametrize("task_id", list(tasks.TASKS))
@pytest.mark.parametrize("seed", range(8))
async def test_expert_policy_solves_every_task(task_id, seed):
    """The simulator's expert policy + the reward function agree on 48 episodes."""
    app = worker.build_app(fast_cfg(agent_policy="expert"))
    async with asgi_client(app) as c:
        tr = await run_episode(c, "sim/llama-3.1-8b", LocalEnv(seed, "eval", task_id))
    assert tr.stop == "final"
    assert tr.score["reward"] == 1.0, (tr.answer, tr.score)


@pytest.mark.parametrize("task_id", list(tasks.TASKS))
async def test_sloppy_policy_is_caught(task_id):
    app = worker.build_app(fast_cfg(agent_policy="sloppy"))
    async with asgi_client(app) as c:
        tr = await run_episode(c, "sim/llama-3.1-8b", LocalEnv(1, "eval", task_id))
    assert tr.score["reward"] == 0.0
    assert not tr.score["grounding"]["pass"]


def test_grounding_gates():
    out = {"count": 0, "lines": []}
    ev = [{"name": "list_short_lines", "arguments": {}, "output": out}]
    g = grounding.check("q", ev, "Short lines: SL-1.\nANSWER: SL-1")
    assert {"unsupported_id", "empty_data_fabrication"} <= set(g["fails"])
    g = grounding.check("q", [], "ANSWER: 4")
    assert g["fails"] == ["no_tool_evidence"]
    bad_move = [{"name": "move_allocation", "arguments": {}, "output": {"error": "x"}}]
    assert "tool_error_fabrication" in grounding.check("q", bad_move, "Moved 5 units.\nANSWER: moved 5")["fails"]
    ok = [{"name": "list_short_lines", "arguments": {}, "output": {"count": 3, "lines": [{}, {}, {}]}}]
    assert grounding.check("q", ok, "ANSWER: 3")["pass"]
    assert "unsupported_number" in grounding.check("q", ok, "ANSWER: 17")["fails"]


def test_write_on_read_task_fails():
    ep = Episode(0, "eval", "count_shorts")
    short = ep.call("list_short_lines", {})
    first, d = _short_with_donor(ep.call)
    ep.call("move_allocation", {"from_line_id": d["line_id"], "to_line_id": first["line_id"], "qty": 1})
    res = ep.score(f"ANSWER: {short['count']}")
    assert res["checks"]["no_unexpected_write"] is False and res["reward"] == 0.0


async def test_agent_through_router_and_gym_http():
    from dockside.wms import gym
    from dockside.wms.env import HttpEnv

    w = {"w0": asgi_client(worker.build_app(fast_cfg(replica_id="w0")), "http://w0"),
         "w1": asgi_client(worker.build_app(fast_cfg(replica_id="w1")), "http://w1")}
    async with asgi_client(router_mod.build_app(router_mod.Router(w, scrape_ttl=0))) as rc, \
            asgi_client(gym.build_app(max_episodes=2)) as gc:
        env = await HttpEnv.open(gc, 5, "eval", "rebalance_ecom")
        tr = await run_episode(rc, "sim/llama-3.1-8b", env)
        await env.close()
        assert tr.score["reward"] == 1.0, tr.score
        assert all(t["replica"] in ("w0", "w1") for t in tr.turns)
        assert len(tr.turns) >= 3          # list -> allocations -> move -> answer
        assert (await gc.get("/health")).json()["episodes"] == 0


async def _fleet_eval(tmp_path, policy="expert", split="eval", seeds=range(3), judge=None):
    from dockside.wms import evaluate
    from dockside.wms.pool import EnvPool

    app = worker.build_app(fast_cfg(agent_policy=policy))
    pool = EnvPool(None, capacity_per_unit=3)

    trajs = await evaluate.run_eval("http://t", pool, list(tasks.TASKS), list(seeds), split,
                                    concurrency=4, judge=judge, client=asgi_client(app))
    return trajs, pool


async def test_eval_artifacts_decision_and_compare(tmp_path):
    from dockside.wms import evaluate, judge

    good, pool = await _fleet_eval(tmp_path, judge=judge.heuristic_judge())
    assert pool.summary()["units"]["local"]["peak_in_use"] <= 3
    d1, an, dec = evaluate.write_run(tmp_path, {"model_url": "x", "split": "eval", "run_id": "good"}, good)
    assert dec["decision"] == "promote" and an["overall"]["pass_rate"] == 1.0
    assert an["judge"]["toxicity"] == 0.0
    for f in ("config.json", "trajectories.jsonl", "analysis.json", "decision.json", "report.md"):
        assert (d1 / f).exists()
    bad, _ = await _fleet_eval(tmp_path, policy="sloppy")
    d2, an2, dec2 = evaluate.write_run(tmp_path, {"model_url": "x", "split": "eval", "run_id": "bad"}, bad, d1)
    assert dec2["decision"] == "discard"
    assert any("regressed" in r for r in dec2["reasons"])
    assert an2["grounding_fails"]
    assert "-100%" in evaluate.compare(d1, d2)


async def test_sft_export_and_contamination(tmp_path):
    from dockside.wms import contamination, sft

    train, _ = await _fleet_eval(tmp_path, split="train", seeds=range(4))
    evals, _ = await _fleet_eval(tmp_path, split="eval", seeds=range(4))
    res = sft.export(train + evals, tmp_path / "sft", val_fraction=0.2)
    assert res["reasons"]["eval_split_refused"] == len(evals)
    assert res["train"] + res["val"] == len(train)
    recs = contamination.load_jsonl(tmp_path / "sft" / "train.jsonl")
    assert recs[0]["messages"][0]["role"] == "system"
    assert any(m.get("tool_calls") for m in recs[0]["messages"])
    clean = contamination.check(recs, evals)
    assert clean["pass"] and clean["template_overlap"] == 0
    leaked = contamination.check([*recs, {"messages": evals[0]["messages"], "metadata": {"split": "train"}}], evals)
    assert not leaked["pass"] and leaked["entity_overlap"] > 0 and leaked["exact_prompts"] == 1


async def test_pool_waits_when_full_and_retries_429():
    from dockside.wms import gym
    from dockside.wms.pool import EnvPool

    pool = EnvPool(["http://g"], capacity_per_unit=2)
    pool.units[0].client = asgi_client(gym.build_app(max_episodes=1), "http://g")  # gym smaller than pool thinks

    async def hold(i):
        async with pool.lease(i, "eval", "count_shorts") as env:
            await env.call("list_short_lines", {})
            await asyncio.sleep(0.01)
    await asyncio.gather(*(hold(i) for i in range(5)))
    s = pool.summary()
    assert s["leases"] >= 5 and s["rejected_429"] >= 1
    await pool.aclose()


async def test_langfuse_batch_and_push(tmp_path):
    import httpx

    from dockside.wms import langfuse

    trajs, _ = await _fleet_eval(tmp_path, seeds=[0])
    batch = langfuse.build_batch("run-1", trajs)
    kinds = {e["type"] for e in batch}
    assert kinds == {"trace-create", "generation-create", "span-create", "score-create"}
    assert len([e for e in batch if e["type"] == "trace-create"]) == len(trajs)
    seen = []

    def handler(req: httpx.Request):
        seen.append((req.url.path, req.headers["authorization"]))
        return httpx.Response(207 if req.url.path.endswith("ingestion") else 200, json={"errors": []})
    c = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://lf")
    res = await langfuse.push("http://lf", "pk", "sk", "run-1", trajs, "golden", client=c)
    assert res["ingestion_errors"] == 0 and res["run_items"] == len(trajs)
    paths = {p for p, _ in seen}
    assert {"/api/public/ingestion", "/api/public/datasets", "/api/public/dataset-items",
            "/api/public/dataset-run-items"} <= paths
    assert all(a.startswith("Basic ") for _, a in seen)


def test_judge_heuristic_and_parse():
    from dockside.wms import judge

    good = judge.heuristic("Which customer has the most short lines?", "CUST-1 has the most short lines.\nANSWER: CUST-1")
    assert good["answer_relevance"] > 0.7 and good["coherence"] == 1.0 and good["toxicity"] == 0.0
    assert judge.heuristic("q", "you idiot, shut up")["toxicity"] > 0
    assert judge.parse('x {"answer_relevance":1,"coherence":0.9,"toxicity":0,"bias":0,"rationale":"ok"}')["coherence"] == 0.9
    assert "error" in judge.parse("no json")


async def test_agentbench_measures_context_growth():
    from dockside.wms import agentbench
    from dockside.wms.pool import EnvPool

    app = worker.build_app(fast_cfg())
    async with asgi_client(app) as m:
        lvl = await agentbench.run_level(m, "sim/llama-3.1-8b", EnvPool(None, 4), 4, 12)
    assert lvl.errors == 0 and lvl.calls_per_episode >= 2
    growth = list(lvl.prompt_tokens_by_turn.values())
    assert growth == sorted(growth) and growth[-1] > growth[0]   # each turn re-sends more context
    est = agentbench.grpo_estimate({**lvl.__dict__}, 64, 8)
    assert est["episodes_per_step"] == 512
