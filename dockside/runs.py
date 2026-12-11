"""Reproducible runs: plan -> deploy -> validate -> bench -> diagnose -> report.

Every run writes runs/<id>/ with the exact config, a manifest (config hash, git commit,
image digests, tool versions) and each stage's output, so `dockside replay <id>` can
re-execute it later and diff the results against the original.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path

import httpx
import yaml

from . import bench, conformance, diagnose, pins
from .planner import ClusterSpec, plan_serving, recommend

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "-p", "dockside"]


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def _sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=ROOT, **kw)


def manifest(cfg: dict) -> dict:
    git = _sh(["git", "rev-parse", "HEAD"])
    img = _sh(["docker", "image", "inspect", "dockside-sim:dev", "--format", "{{.Id}}"])
    return {
        "config_sha256_12": config_hash(cfg),
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "sim_image_id": img.stdout.strip() if img.returncode == 0 else None,
        "deploy_images": sorted({ref for _, _, ref in pins.find_images(ROOT)}),
        "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in ("fastapi", "httpx", "uvicorn", "pydantic")},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def stage_plan(cfg: dict) -> dict:
    cl = ClusterSpec(**cfg["cluster"])
    serving = cfg.get("serving", {})
    layout = cfg.get("layout", "auto")
    if layout == "auto":
        p = recommend(cfg["model"], cfg["gpu"], cl, **serving)[0]
    else:
        p = plan_serving(cfg["model"], cfg["gpu"], cl, layout["tp"], layout.get("pp", 1), **serving)
    from .planner import MODELS

    return {**p.to_dict(), "vllm_args": p.vllm_args(MODELS[cfg["model"]].name)}


def sim_env(cfg: dict, plan: dict) -> str:
    sim = cfg.get("sim", {})
    fault, fault_replica = sim.get("fault", "none"), sim.get("fault_replica", 1)
    lines = [
        f"MODEL_NAME=sim/{cfg['model']}",
        f"TP={plan['tp']}", f"PP={plan['pp']}",
        f"KV_CAPACITY_TOKENS={plan['kv_tokens_per_replica']}",
        f"MAX_MODEL_LEN={plan['max_model_len']}", f"MAX_NUM_SEQS={plan['max_num_seqs']}",
        f"DECODE_MS_PER_TOKEN={plan['est_decode_ms_per_token'] or 10}",
        f"PREFILL_MS_PER_1K={plan['est_prefill_ms_per_1k_tokens'] or 50}",
        f"SPEED_SCALE={sim.get('speed_scale', 1.0)}",
        f"UPSTREAM_TIMEOUT={sim.get('upstream_timeout', 30)}",
    ]
    for i in (0, 1):
        f = fault if i == fault_replica else "none"
        lines += [f"FAULT_{i}={f}", f"FAULT_AFTER_{i}={sim.get('fault_after', 0)}"]
    return "\n".join(lines) + "\n"


def stage_deploy(cfg: dict, plan: dict, run_dir: Path) -> dict:
    env_file = run_dir / "sim.env"
    env_file.write_text(sim_env(cfg, plan), encoding="utf-8")
    t0 = time.perf_counter()
    r = _sh([*COMPOSE, "--env-file", str(env_file), "up", "-d", "--build", "--wait",
             "--force-recreate"], timeout=900)
    if r.returncode:
        raise RuntimeError(f"compose up failed:\n{r.stdout}\n{r.stderr}")
    return {"mode": "compose", "seconds": round(time.perf_counter() - t0, 1)}


async def _validate_bench_diag(url: str, cfg: dict, logs_from: str | None) -> dict:
    b = cfg.get("bench", {})
    timeout = httpx.Timeout(float(cfg.get("client_timeout", 120)))
    async with httpx.AsyncClient(base_url=url, timeout=timeout) as c:
        conf = await conformance.run_conformance(c, skip=tuple(cfg.get("skip_checks", ())))
        rows = await bench.run_bench(
            c, tuple(b.get("levels", (1, 8, 32))), b.get("requests_per_level", 32),
            b.get("prompt_tokens", 256), b.get("max_tokens", 64),
        ) if b.get("enabled", True) else []
        metrics: dict[str, float] = {}
        unhealthy: list[str] = []
        dbg = await c.get("/debug/replicas")
        if dbg.status_code == 200:
            for name, r in dbg.json().items():
                if not r["healthy"]:
                    unhealthy.append(name)
                for k, v in r["metrics"].items():
                    metrics[k] = metrics.get(k, 0) + v
            metrics["vllm:gpu_cache_usage_perc"] = max(
                (r["metrics"].get("vllm:gpu_cache_usage_perc", 0) for r in dbg.json().values()),
                default=0,
            )
        else:
            metrics = diagnose.parse_metrics((await c.get("/metrics")).text)
    if logs_from == "compose":
        logs = _sh([*COMPOSE, "logs", "--no-color"]).stdout
    elif logs_from:
        logs = Path(logs_from).read_text(encoding="utf-8", errors="replace")  # noqa: ASYNC240
    else:
        logs = ""
    return {
        "conformance": conformance.results_to_dicts(conf),
        "bench": bench.to_dicts(rows),
        "findings": diagnose.to_dicts(diagnose.diagnose(logs, metrics, unhealthy)),
    }


def report_md(cfg: dict, man: dict, plan: dict, res: dict, compare: dict | None) -> str:
    ok = sum(c["passed"] for c in res["conformance"])
    lines = [
        f"# Run report: {cfg.get('name', 'unnamed')}",
        "",
        f"config `{man['config_sha256_12']}` | git `{(man['git_commit'] or 'n/a')[:10]}` | "
        f"sim image `{(man['sim_image_id'] or 'n/a')[:19]}` | {man['created_utc']}",
        "",
        "## Plan",
        f"- {plan['model']} on {plan['gpu']}: TP={plan['tp']} PP={plan['pp']} x "
        f"{plan['replicas']} replica(s), {plan['gpus_used']} GPUs",
        f"- weights {plan['weights_gib_per_gpu']} GiB/GPU, KV {plan['kv_gib_per_gpu']} GiB/GPU "
        f"= {plan['kv_tokens_per_replica']:,} tokens/replica "
        f"({plan['max_full_len_seqs']} seqs at {plan['max_model_len']} ctx)",
        f"- est decode {plan['est_decode_ms_per_token']} ms/token "
        f"(TP all-reduce {plan['est_tp_allreduce_ms_per_token']} ms), fits={plan['fits']}",
        f"- launch: `{' '.join(plan['vllm_args'])}`",
        *[f"- warning: {w}" for w in plan["warnings"]],
        "",
        f"## Conformance ({ok}/{len(res['conformance'])} passed)",
        "| check | result | detail | s |",
        "|---|---|---|---|",
        *[f"| {c['name']} | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} | {c['seconds']} |"
          for c in res["conformance"]],
        "",
        "## Benchmark",
        bench.to_markdown([bench.LevelResult(**r) for r in res["bench"]]) if res["bench"] else "_skipped_",
        "",
        "## Diagnosis",
        *([f"- **{f['kind']}** ({f['severity']}): {f['evidence']}\n"
           + "\n".join(f"  - {x}" for x in f["remediation"]) for f in res["findings"]]
          or ["- no findings"]),
    ]
    if compare:
        lines += ["", f"## Replay vs {compare['original']}", "| conc | metric | original | replay | delta |",
                  "|---|---|---|---|---|"]
        lines += [f"| {d['concurrency']} | {d['metric']} | {d['a']} | {d['b']} | {d['delta_pct']}% |"
                  for d in compare["bench"]]
        lines += [f"- conformance changed: {compare['conformance_changed'] or 'none'}"]
    return "\n".join(lines) + "\n"


def compare_runs(a: dict, b: dict) -> dict:
    rows = []
    for ra, rb in zip(a["bench"], b["bench"], strict=False):
        for k in ("ttft_p50_ms", "e2e_p50_ms", "output_tok_per_s"):
            x, y = ra[k], rb[k]
            rows.append({"concurrency": ra["concurrency"], "metric": k, "a": x, "b": y,
                         "delta_pct": round((y - x) / x * 100, 1) if x else None})
    ca = {c["name"]: c["passed"] for c in a["conformance"]}
    cb = {c["name"]: c["passed"] for c in b["conformance"]}
    return {"bench": rows, "conformance_changed": [k for k in ca if ca[k] != cb.get(k)]}


def execute(cfg: dict, url: str | None = None, logs: str | None = None,
            keep_up: bool = False, replay_of: str | None = None) -> Path:
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{config_hash(cfg)}"
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    stages: dict[str, dict] = {}
    t = time.perf_counter()
    plan = stage_plan(cfg)
    stages["plan"] = {"seconds": round(time.perf_counter() - t, 3)}
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    if not plan["fits"]:
        print("plan does not fit; continuing so the report records why")

    target = url or cfg.get("target", {}).get("url")
    deployed = False
    if not url and cfg.get("target", {}).get("mode", "compose") == "compose":
        stages["deploy"] = stage_deploy(cfg, plan, run_dir)
        deployed = True
        target = target or "http://localhost:8080"
        logs = logs or "compose"
    man = manifest(cfg)
    try:
        t = time.perf_counter()
        res = asyncio.run(_validate_bench_diag(target, cfg, logs))
        stages["validate_bench_diagnose"] = {"seconds": round(time.perf_counter() - t, 1)}
    finally:
        if deployed and not keep_up:
            _sh([*COMPOSE, "down"])
    man["stages"] = stages
    man["target"] = target
    compare = None
    if replay_of:
        orig = json.loads((RUNS / replay_of / "results.json").read_text(encoding="utf-8"))
        compare = {"original": replay_of, **compare_runs(orig, res)}
        man["replay_of"] = replay_of
    (run_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(report_md(cfg, man, plan, res, compare), encoding="utf-8")
    return run_dir


def replay(run_id: str, **kw) -> Path:
    cfg = load_config(RUNS / run_id / "config.yaml")
    return execute(cfg, replay_of=run_id, **kw)
