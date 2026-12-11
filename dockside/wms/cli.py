"""CLI commands for the warehouse agent: agent, eval, eval-compare, sft-export,
contamination, langfuse, bench-agent. Registered by dockside.cli."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx

from . import agentbench, contamination, evaluate, judge, langfuse, sft
from .agent import run_episode
from .pool import EnvPool
from .tasks import TASKS

RUNS = Path("runs")


def _seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _tasks(spec: str) -> list[str]:
    return list(TASKS) if spec == "all" else spec.split(",")


def _pool(a) -> EnvPool:
    return EnvPool(a.gym or None, a.pool_capacity)


def cmd_agent(a) -> int:
    async def go():
        pool = _pool(a)
        async with httpx.AsyncClient(base_url=a.url, timeout=a.timeout) as m, \
                pool.lease(a.seed, a.split, a.task) as env:
            name = (await m.get("/v1/models")).json()["data"][0]["id"]
            tr = await run_episode(m, name, env, max_turns=a.max_turns)
        await pool.aclose()
        return tr

    tr = asyncio.run(go())
    print(f"TASK  {tr.task_id} (seed {tr.seed}, {tr.split})\nUSER  {tr.prompt}\n")
    for t in tr.turns:
        head = f"turn {t['turn']}  {t['latency_s'] * 1000:.0f}ms  {t.get('prompt_tokens', 0)} prompt tok  {t.get('replica', '')}"
        print(head)
        for c in t.get("tool_calls", []):
            print(f"   -> {c['name']}({json.dumps(c['arguments'])}){'  ERROR ' + c['error'] if c.get('error') else ''}")
    print(f"\nFINAL {tr.answer}\n")
    s = tr.score
    print(f"reward={s['reward']}  correct={s['correct']}  checks={s['checks']}")
    print(f"grounding pass={s['grounding']['pass']} fails={s['grounding']['fails']}  golden={s['golden']}")
    return 0 if s["reward"] == 1.0 else 1


def _judge(a):
    if a.judge == "heuristic":
        return judge.heuristic_judge()
    if a.judge == "llm":
        return judge.llm_judge(a.judge_url or a.url, a.judge_model, os.environ.get("JUDGE_API_KEY"))
    return None


def cmd_eval(a) -> int:
    pool = _pool(a)

    async def go():
        try:
            return await evaluate.run_eval(a.url, pool, _tasks(a.tasks), _seeds(a.seeds), a.split,
                                           a.rollouts, a.concurrency, a.max_turns, judge=_judge(a))
        finally:
            await pool.aclose()

    trajs = asyncio.run(go())
    cfg = {"model_url": a.url, "gym": a.gym or "in-process", "tasks": _tasks(a.tasks), "seeds": a.seeds,
           "split": a.split, "rollouts": a.rollouts, "concurrency": a.concurrency,
           "max_turns": a.max_turns, "judge": a.judge, "pool": pool.summary()}
    if a.run_id:
        cfg["run_id"] = a.run_id
    d, _, decision = evaluate.write_run(Path(a.out), cfg, trajs,
                                        Path(a.baseline) if a.baseline else None)
    print((d / "report.md").read_text(encoding="utf-8"))
    print(f"artifacts: {d}")
    return 0 if decision["decision"] == "promote" or a.allow_discard else 1


def cmd_eval_compare(a) -> int:
    print(evaluate.compare(Path(a.a), Path(a.b)))
    return 0


def cmd_sft_export(a) -> int:
    trajs = [t for d in a.runs for t in evaluate.load_trajectories(Path(d))]
    print(json.dumps(sft.export(trajs, Path(a.out)), indent=2))
    return 0


def cmd_contamination(a) -> int:
    train = contamination.load_jsonl(Path(a.train))
    evals = [t for d in a.eval for t in evaluate.load_trajectories(Path(d))]
    res = contamination.check(train, evals, a.threshold)
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


def cmd_langfuse(a) -> int:
    d = Path(a.run)
    trajs = evaluate.load_trajectories(d)
    host, pk, sk = (os.environ.get(k) for k in ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"))
    if a.push:
        if not (host and pk and sk):
            print("set LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY to push")
            return 2
        print(json.dumps(asyncio.run(langfuse.push(host, pk, sk, d.name, trajs, a.dataset)), indent=2))
    else:
        print(json.dumps(langfuse.write_bundle(d / "langfuse_bundle.json", d.name, trajs, a.dataset), indent=2))
    return 0


def cmd_bench_agent(a) -> int:
    pool = _pool(a)

    async def go():
        try:
            return await agentbench.run(a.url, pool, tuple(a.levels), a.episodes)
        finally:
            await pool.aclose()

    res = asyncio.run(go())
    print("| conc | episodes | err | eps/s | ep p50 s | ep p95 s | calls/ep | gen tok/s | peak ctx | prefix hit |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        print(f"| {r['concurrency']} | {r['episodes']} | {r['errors']} | {r['episodes_per_s']} | "
              f"{r['episode_s_p50']} | {r['episode_s_p95']} | {r['calls_per_episode']} | "
              f"{r['gen_tokens_per_s']} | {r['peak_context_tokens']} | {r['prefix_hit_rate']:.0%} |")
    print(f"\nprompt tokens by turn (last level): {res[-1]['prompt_tokens_by_turn']}")
    est = agentbench.grpo_estimate(res[-1], a.prompts_per_step, a.group_size)
    print(f"GRPO step estimate on this endpoint: {est}")
    if a.json:
        Path(a.json).write_text(json.dumps({"levels": res, "grpo": est}, indent=2))
    return 0 if all(r["errors"] == 0 for r in res) else 1


def add_parsers(sub) -> None:
    def common(s, gym=True):
        s.add_argument("--url", default="http://localhost:8080", help="OpenAI-compatible model endpoint")
        s.add_argument("--timeout", type=float, default=120)
        if gym:
            s.add_argument("--gym", nargs="*", default=[], help="gym unit URLs; none = in-process")
            s.add_argument("--pool-capacity", type=int, default=8, help="episode slots per gym unit")
            s.add_argument("--max-turns", type=int, default=6)

    s = sub.add_parser("agent", help="run one warehouse-agent episode and show every turn")
    common(s)
    s.add_argument("--task", choices=list(TASKS), default="rebalance_ecom")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", choices=["train", "eval"], default="eval")
    s.set_defaults(fn=cmd_agent)

    s = sub.add_parser("eval", help="evaluate the agent: tasks x seeds x rollouts -> artifacts + decision")
    common(s)
    s.add_argument("--tasks", default="all")
    s.add_argument("--seeds", default="0-9", help="e.g. 0-9 or 1,5,7")
    s.add_argument("--split", choices=["train", "eval"], default="eval")
    s.add_argument("--rollouts", type=int, default=1)
    s.add_argument("--concurrency", type=int, default=8)
    s.add_argument("--judge", choices=["none", "heuristic", "llm"], default="heuristic")
    s.add_argument("--judge-url")
    s.add_argument("--judge-model")
    s.add_argument("--baseline", help="earlier eval run dir: fail on per-task regression")
    s.add_argument("--out", default=str(RUNS))
    s.add_argument("--run-id")
    s.add_argument("--allow-discard", action="store_true", help="exit 0 even on discard")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("eval-compare", help="pass rate per task, run A vs run B")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(fn=cmd_eval_compare)

    s = sub.add_parser("sft-export", help="good train-split trajectories -> tool-calling SFT JSONL")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", default="data/sft")
    s.set_defaults(fn=cmd_sft_export)

    s = sub.add_parser("contamination", help="check SFT data against eval runs for leakage")
    s.add_argument("--train", required=True)
    s.add_argument("--eval", nargs="+", required=True)
    s.add_argument("--threshold", type=float, default=0.8)
    s.set_defaults(fn=cmd_contamination)

    s = sub.add_parser("langfuse", help="export an eval run to Langfuse (bundle file, or --push)")
    s.add_argument("run")
    s.add_argument("--dataset", default="wms-operator-golden")
    s.add_argument("--push", action="store_true")
    s.set_defaults(fn=cmd_langfuse)

    s = sub.add_parser("bench-agent", help="agent rollout load test + GRPO generation estimate")
    common(s)
    s.add_argument("--levels", type=int, nargs="+", default=[1, 4, 16])
    s.add_argument("--episodes", type=int, default=24)
    s.add_argument("--prompts-per-step", type=int, default=64)
    s.add_argument("--group-size", type=int, default=8)
    s.add_argument("--json")
    s.set_defaults(fn=cmd_bench_agent)
