"""dockside: plan, validate, benchmark, diagnose and replay rack-scale inference deployments."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

from . import bench, conformance, diagnose, pins, runs, scm
from .k8s import render_lws
from .planner import GPUS, MODELS, ClusterSpec, plan_serving, recommend, rl_split


def _plan_table(plans) -> str:
    rows = ["| TP | PP | replicas | weights GiB/GPU | KV tok/replica | full-ctx seqs | "
            "decode ms/tok | TP crosses nodes | fits |", "|" + "---|" * 9]
    for p in plans:
        rows.append(
            f"| {p.tp} | {p.pp} | {p.replicas} | {p.weights_gib_per_gpu} | "
            f"{p.kv_tokens_per_replica:,} | {p.max_full_len_seqs} | "
            f"{p.est_decode_ms_per_token} | {'yes' if p.tp_spans_nodes else 'no'} | "
            f"{'yes' if p.fits else 'NO'} |"
        )
    return "\n".join(rows)


def cmd_plan(a) -> int:
    cl = ClusterSpec(a.nodes, a.gpus_per_node)
    kw = {"gpu_memory_utilization": a.gpu_mem_util, "max_model_len": a.max_model_len,
          "max_num_seqs": a.max_num_seqs}
    if a.tp:
        plans = [plan_serving(a.model, a.gpu, cl, a.tp, a.pp, **kw)]
    else:
        plans = recommend(a.model, a.gpu, cl, **kw)[: a.top]
    best = plans[0]
    if a.emit == "json":
        print(json.dumps([p.to_dict() for p in plans], indent=2))
    elif a.emit == "k8s":
        print(render_lws(best, a.gpus_per_node))
    elif a.emit == "env":
        print(runs.sim_env({"model": a.model}, {**best.to_dict()}))
    else:
        m, g = MODELS[a.model], GPUS[a.gpu]
        print(f"# {m.name} on {a.nodes}x{a.gpus_per_node} {g.name}\n")
        if g.note:
            print(f"> {g.note}\n")
        print(_plan_table(plans))
        print(f"\nRecommended launch:\n  {' '.join(best.vllm_args(m.name))}")
        for w in best.warnings:
            print(f"  ! {w}")
    return 0 if best.fits else 2


def cmd_rl_split(a) -> int:
    s = rl_split(a.model, a.gpu, ClusterSpec(a.nodes, a.gpus_per_node), a.gen_nodes, a.gen_tp)
    print(f"{s.total_gpus} GPUs -> {s.train_gpus} training + {s.gen_gpus} vLLM generation")
    for n in s.notes:
        print(f"  - {n}")
    return 0


def cmd_validate(a) -> int:
    async def go():
        async with httpx.AsyncClient(base_url=a.url, timeout=a.timeout) as c:
            return await conformance.run_conformance(c, skip=tuple(a.skip))

    res = asyncio.run(go())
    for r in res:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.name:<14} {r.seconds:>6.2f}s  {r.detail}")
    return 0 if all(r.passed for r in res) else 1


def cmd_scm(a) -> int:
    if a.show:
        sc = scm.build_scenarios()[0]
        print(sc.prompt() + "\n\n(expected: " + sc.golden + ")")
        return 0

    async def go():
        async with httpx.AsyncClient(base_url=a.url, timeout=a.timeout) as c:
            return await scm.run_scm(c, repeat=a.repeat)

    res = asyncio.run(go())
    for r in res:
        print(f"{'PASS' if r.ok else 'FAIL'}  {r.scenario:<20} expected={r.expected:<16} "
              f"got={r.got:<16} {r.seconds * 1000:>6.0f}ms  {r.replica}")
    ok = sum(r.ok for r in res)
    print(f"\n{ok}/{len(res)} correct; prompt = {res[0].prompt_tokens} tokens, shared by every question")
    return 0 if ok == len(res) else 1


def cmd_bench(a) -> int:
    async def go():
        async with httpx.AsyncClient(base_url=a.url, timeout=a.timeout) as c:
            return await bench.run_bench(c, tuple(a.levels), a.requests, a.prompt_tokens, a.max_tokens)

    print(bench.to_markdown(asyncio.run(go())))
    return 0


def cmd_diagnose(a) -> int:
    logs = Path(a.logs).read_text(encoding="utf-8", errors="replace") if a.logs else ""
    metrics = ""
    if a.metrics_url:
        metrics = httpx.get(a.metrics_url, timeout=10).text
    elif a.metrics:
        metrics = Path(a.metrics).read_text(encoding="utf-8")
    fs = diagnose.diagnose(logs, metrics)
    for f in fs:
        print(f"[{f.severity}] {f.kind}: {f.evidence}")
        for r in f.remediation:
            print(f"    - {r}")
    if not fs:
        print("no findings")
    return 1 if any(f.severity == "critical" for f in fs) else 0


def cmd_run(a) -> int:
    d = runs.execute(runs.load_config(a.config), url=a.url, logs=a.logs, keep_up=a.keep_up)
    print((d / "report.md").read_text(encoding="utf-8"))
    print(f"run saved to {d}")
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    return 0 if all(c["passed"] for c in res["conformance"]) or a.allow_fail else 1


def cmd_replay(a) -> int:
    d = runs.replay(a.run_id, url=a.url, keep_up=a.keep_up)
    print((d / "report.md").read_text(encoding="utf-8"))
    print(f"replay saved to {d}")
    return 0


def cmd_pins(a) -> int:
    root = Path(a.root)
    if a.action == "lint":
        bad = pins.unpinned(root)
        for p, ln, ref in bad:
            print(f"{p.relative_to(root)}:{ln}: image not pinned by digest: {ref}")
        print(f"{len(bad)} unpinned image(s)")
        return 1 if bad else 0
    for c in pins.pin(root, dry_run=a.dry_run):
        print(c)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dockside", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("plan", help="size TP/PP, KV cache and launch args for a model on a rack")
    s.add_argument("--model", choices=MODELS, default="llama-3.1-70b")
    s.add_argument("--gpu", choices=GPUS, default="h100-80g")
    s.add_argument("--nodes", type=int, default=2)
    s.add_argument("--gpus-per-node", type=int, default=8)
    s.add_argument("--tp", type=int)
    s.add_argument("--pp", type=int, default=1)
    s.add_argument("--gpu-mem-util", type=float, default=0.90)
    s.add_argument("--max-model-len", type=int)
    s.add_argument("--max-num-seqs", type=int, default=256)
    s.add_argument("--top", type=int, default=6)
    s.add_argument("--emit", choices=["table", "json", "k8s", "env"], default="table")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("rl-split", help="split a cluster into RL training + vLLM generation")
    s.add_argument("--model", choices=MODELS, default="llama-3.1-8b")
    s.add_argument("--gpu", choices=GPUS, default="b200-180g")
    s.add_argument("--nodes", type=int, default=4)
    s.add_argument("--gpus-per-node", type=int, default=8)
    s.add_argument("--gen-nodes", type=int, default=1)
    s.add_argument("--gen-tp", type=int, default=2)
    s.set_defaults(fn=cmd_rl_split)

    for name, fn, h in (("validate", cmd_validate, "run Day0 conformance checks"),
                        ("bench", cmd_bench, "measure TTFT / ITL / throughput")):
        s = sub.add_parser(name, help=h)
        s.add_argument("--url", default="http://localhost:8080")
        s.add_argument("--timeout", type=float, default=120)
        if name == "validate":
            s.add_argument("--skip", nargs="*", default=[])
        else:
            s.add_argument("--levels", type=int, nargs="+", default=[1, 8, 32])
            s.add_argument("--requests", type=int, default=32)
            s.add_argument("--prompt-tokens", type=int, default=256)
            s.add_argument("--max-tokens", type=int, default=64)
        s.set_defaults(fn=fn)

    s = sub.add_parser("scm", help="ask supply-chain questions through the endpoint and score the answers")
    s.add_argument("--url", default="http://localhost:8080")
    s.add_argument("--timeout", type=float, default=120)
    s.add_argument("--repeat", type=int, default=1, help="send each question N times at once")
    s.add_argument("--show", action="store_true", help="print one full prompt and exit")
    s.set_defaults(fn=cmd_scm)

    s = sub.add_parser("diagnose", help="classify failures from logs/metrics")
    s.add_argument("--logs")
    s.add_argument("--metrics")
    s.add_argument("--metrics-url")
    s.set_defaults(fn=cmd_diagnose)

    s = sub.add_parser("run", help="plan -> deploy -> validate -> bench -> diagnose -> report")
    s.add_argument("config")
    s.add_argument("--url", help="skip deploy and test an existing endpoint (e.g. real vLLM)")
    s.add_argument("--logs", help="log file to diagnose when using --url")
    s.add_argument("--keep-up", action="store_true")
    s.add_argument("--allow-fail", action="store_true", help="exit 0 even if checks fail")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("replay", help="re-run a stored run and diff against it")
    s.add_argument("run_id")
    s.add_argument("--url")
    s.add_argument("--keep-up", action="store_true")
    s.set_defaults(fn=cmd_replay)

    s = sub.add_parser("pins", help="lint or pin container images by digest")
    s.add_argument("action", choices=["lint", "pin"])
    s.add_argument("--root", default=str(runs.ROOT))
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_pins)

    from .wms.cli import add_parsers

    add_parsers(sub)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
