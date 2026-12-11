"""Evaluation runner: scenarios x rollouts -> trajectories -> analysis -> promote/discard.

Artifact contract, one directory per run (runs/eval-<timestamp>/):
  config.json         what was run: model, endpoint, tasks, seeds, split, thresholds
  trajectories.jsonl  one line per episode: messages, per-turn timing/tokens/replica, score
  analysis.json       aggregate metrics, overall and per task
  decision.json       promote or discard, with the reason for every failed gate
  report.md           the same, readable

Live evaluation (run episodes, score, save) is separate from offline analysis (analyse,
compare, export to Langfuse, build SFT data), so a saved run can be re-analysed, compared
against a baseline or exported later without calling the model again.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx

from .agent import run_episode
from .pool import EnvPool

DEFAULT_GATES = {"min_pass_rate": 0.9, "max_grounding_fail_rate": 0.05,
                 "max_tool_error_rate": 0.10, "max_task_regression": 0.05}


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(q * (len(xs) - 1)))], 4)


async def run_eval(model_url: str, pool: EnvPool, task_ids: list[str], seeds: list[int],
                   split: str = "eval", rollouts: int = 1, concurrency: int = 8, max_turns: int = 6,
                   model_name: str | None = None, judge=None, http_timeout: float = 120,
                   client: httpx.AsyncClient | None = None) -> list[dict]:
    jobs = [(t, s) for t in task_ids for s in seeds for _ in range(rollouts)]
    sem = asyncio.Semaphore(concurrency)
    async with client or httpx.AsyncClient(base_url=model_url, timeout=http_timeout) as model:
        if model_name is None:
            model_name = (await model.get("/v1/models")).json()["data"][0]["id"]

        async def one(task_id: str, seed: int) -> dict:
            async with sem, pool.lease(seed, split, task_id) as env:
                tr = await run_episode(model, model_name, env, max_turns=max_turns)
            if judge is not None:
                tr.judge = await judge(tr.prompt, tr.answer)
            return {**tr.to_dict(), "model": model_name}

        return list(await asyncio.gather(*(one(t, s) for t, s in jobs)))


def analyse(trajs: list[dict]) -> dict:
    def block(ts: list[dict]) -> dict:
        n = len(ts) or 1
        calls = sum(t["score"]["grounding"]["tool_calls"] for t in ts)
        errs = sum(t["score"]["grounding"]["tool_errors"] for t in ts)
        turns = [t for tr in ts for t in tr["turns"]]
        return {
            "episodes": len(ts),
            "pass_rate": round(sum(t["score"]["reward"] for t in ts) / n, 4),
            "correct_rate": round(sum(t["score"]["correct"] for t in ts) / n, 4),
            "grounding_fail_rate": round(sum(not t["score"]["grounding"]["pass"] for t in ts) / n, 4),
            "tool_error_rate": round(errs / calls, 4) if calls else 0.0,
            "mean_turns": round(statistics.mean(len(t["turns"]) for t in ts), 2) if ts else 0,
            "mean_tool_calls": round(calls / n, 2),
            "episode_s_p50": _pct([t["seconds"] for t in ts], 0.5),
            "episode_s_p95": _pct([t["seconds"] for t in ts], 0.95),
            "tokens_per_episode": round(sum(x.get("prompt_tokens", 0) + x.get("completion_tokens", 0)
                                            for x in turns) / n, 1),
            "prefix_hit_rate": round(sum(x.get("prefix_hit", False) for x in turns) / (len(turns) or 1), 4),
        }

    by_task = defaultdict(list)
    for t in trajs:
        by_task[t["task_id"]].append(t)
    by_turn = defaultdict(list)
    for t in trajs:
        for x in t["turns"]:
            by_turn[x["turn"]].append(x.get("prompt_tokens", 0))
    out = {
        "overall": block(trajs),
        "per_task": {k: block(v) for k, v in sorted(by_task.items())},
        "grounding_fails": dict(Counter(f for t in trajs for f in t["score"]["grounding"]["fails"])),
        "stop_reasons": dict(Counter(t["stop"] for t in trajs)),
        "replicas": dict(Counter(x["replica"] for t in trajs for x in t["turns"] if x.get("replica"))),
        "prompt_tokens_by_turn": {k: round(statistics.mean(v), 1) for k, v in sorted(by_turn.items())},
        "models": sorted({t.get("model", "") for t in trajs}),
    }
    judged = [t["judge"] for t in trajs if t.get("judge") and "error" not in t["judge"]]
    if judged:
        keys = [k for k in judged[0] if isinstance(judged[0][k], (int, float))]
        out["judge"] = {k: round(statistics.mean(j[k] for j in judged if k in j), 4) for k in keys}
    return out


def decide(analysis: dict, gates: dict | None = None, baseline: dict | None = None) -> dict:
    g = {**DEFAULT_GATES, **(gates or {})}
    o, reasons = analysis["overall"], []
    if o["pass_rate"] < g["min_pass_rate"]:
        reasons.append(f"pass_rate {o['pass_rate']} < {g['min_pass_rate']}")
    if o["grounding_fail_rate"] > g["max_grounding_fail_rate"]:
        reasons.append(f"grounding_fail_rate {o['grounding_fail_rate']} > {g['max_grounding_fail_rate']}")
    if o["tool_error_rate"] > g["max_tool_error_rate"]:
        reasons.append(f"tool_error_rate {o['tool_error_rate']} > {g['max_tool_error_rate']}")
    if baseline:
        for task, b in baseline["per_task"].items():
            cur = analysis["per_task"].get(task)
            if cur and b["pass_rate"] - cur["pass_rate"] > g["max_task_regression"]:
                reasons.append(f"{task} regressed {b['pass_rate']} -> {cur['pass_rate']}")
    return {"decision": "discard" if reasons else "promote", "reasons": reasons, "gates": g,
            "compared_to_baseline": baseline is not None}


def report(cfg: dict, analysis: dict, decision: dict) -> str:
    o = analysis["overall"]
    lines = [f"# Agent eval {cfg['run_id']}", "",
             f"Model `{', '.join(analysis['models'])}` at `{cfg['model_url']}`, split `{cfg['split']}`, "
             f"{o['episodes']} episodes.", "",
             f"**Decision: {decision['decision'].upper()}**"]
    lines += [f"- {r}" for r in decision["reasons"]]
    lines += ["", "| task | episodes | pass | correct | grounding fail | tool err | turns | p50 s |",
              "|---|---|---|---|---|---|---|---|"]
    for k, v in [*analysis["per_task"].items(), ("**overall**", o)]:
        lines.append(f"| {k} | {v['episodes']} | {v['pass_rate']:.0%} | {v['correct_rate']:.0%} | "
                     f"{v['grounding_fail_rate']:.0%} | {v['tool_error_rate']:.0%} | {v['mean_turns']} | "
                     f"{v['episode_s_p50']} |")
    lines += ["", f"Grounding fails: {analysis['grounding_fails'] or 'none'}",
              f"Stop reasons: {analysis['stop_reasons']}",
              f"Replicas: {analysis['replicas']}",
              f"Prompt tokens by turn (context growth): {analysis['prompt_tokens_by_turn']}"]
    if "judge" in analysis:
        lines.append(f"Judge means: {analysis['judge']}")
    return "\n".join(lines) + "\n"


def write_run(root: Path, cfg: dict, trajs: list[dict], baseline_dir: Path | None = None,
              gates: dict | None = None) -> tuple[Path, dict, dict]:
    run_id = cfg.setdefault("run_id", "eval-" + time.strftime("%Y%m%d-%H%M%S"))
    d = root / run_id
    d.mkdir(parents=True, exist_ok=True)
    analysis = analyse(trajs)
    base = json.loads((baseline_dir / "analysis.json").read_text()) if baseline_dir else None
    decision = decide(analysis, gates, base)
    cfg["baseline"] = str(baseline_dir) if baseline_dir else None
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    with (d / "trajectories.jsonl").open("w", encoding="utf-8") as f:
        for t in trajs:
            f.write(json.dumps(t) + "\n")
    (d / "analysis.json").write_text(json.dumps(analysis, indent=2))
    (d / "decision.json").write_text(json.dumps(decision, indent=2))
    (d / "report.md").write_text(report(cfg, analysis, decision), encoding="utf-8")
    return d, analysis, decision


def load_trajectories(run_dir: Path) -> list[dict]:
    return [json.loads(x) for x in (run_dir / "trajectories.jsonl").read_text(encoding="utf-8").splitlines() if x]


def compare(a_dir: Path, b_dir: Path) -> str:
    a = json.loads((a_dir / "analysis.json").read_text())
    b = json.loads((b_dir / "analysis.json").read_text())
    rows = ["| task | " + a_dir.name + " | " + b_dir.name + " | delta |", "|---|---|---|---|"]
    for task in [*sorted(set(a["per_task"]) | set(b["per_task"])), "overall"]:
        x = (a["overall"] if task == "overall" else a["per_task"].get(task, {})).get("pass_rate")
        y = (b["overall"] if task == "overall" else b["per_task"].get(task, {})).get("pass_rate")
        delta = f"{(y - x):+.0%}" if x is not None and y is not None else "n/a"
        rows.append(f"| {task} | {x if x is None else f'{x:.0%}'} | {y if y is None else f'{y:.0%}'} | {delta} |")
    return "\n".join(rows)
