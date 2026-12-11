"""Classify multinode serving failures from logs and metrics, and say what to try next.

The signatures are the real ones (NCCL watchdog, torch CUDA OOM, vLLM context errors,
Ray placement), so the same rules work on `kubectl logs` from a GPU cluster.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass
class Finding:
    kind: str
    severity: str  # critical | warning | info
    evidence: str
    remediation: list[str]


RULES: list[tuple[str, re.Pattern, str, list[str]]] = [
    (
        "nccl_collective_timeout",
        re.compile(r"\[Rank (\d+)\] Watchdog caught collective operation timeout: "
                   r"WorkNCCL\(SeqNum=(\d+), OpType=(\w+)"),
        "critical",
        [
            "One rank stopped participating; find it first: the lowest SeqNum across ranks "
            "is the one that fell behind (compare logs from every pod in the group).",
            "Re-run with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET to confirm which "
            "interface/transport each rank picked (NCCL_SOCKET_IFNAME / NCCL_IB_HCA).",
            "If TP spans nodes, move TP inside the node and use PP across nodes "
            "(`dockside plan` shows the per-token all-reduce cost on each link).",
            "Check for a straggler (thermal throttling, a noisy neighbour, a down NIC) "
            "before raising the timeout; a longer timeout only hides it.",
        ],
    ),
    (
        "cuda_oom",
        re.compile(r"(?:torch\.OutOfMemoryError|CUDA out of memory)[^\n]*"),
        "critical",
        [
            "Lower --gpu-memory-utilization (leave headroom for activations / CUDA graphs).",
            "Lower --max-num-seqs or --max-model-len so the scheduler admits fewer tokens.",
            "Raise TP so each GPU holds a smaller weight and KV shard.",
            "Recompute the budget with `dockside plan` using the exact model and GPU.",
        ],
    ),
    (
        "context_too_long",
        re.compile(r"maximum context length is (\d+) tokens"),
        "info",
        ["Client sent prompts longer than --max-model-len; expected 400, not an engine fault."],
    ),
    (
        "ray_placement",
        re.compile(r"(?:Placement group|resources? .*cannot be satisfied|"
                   r"No available node types can fulfill)[^\n]*", re.I),
        "critical",
        [
            "Ray cannot place TP*PP GPU bundles: check every worker pod joined the head "
            "(`ray status`) and requests nvidia.com/gpu equal to GPUs per node.",
        ],
    ),
]


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in re.finditer(r"^(vllm:[a-z_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", text, re.M):
        out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def diagnose(logs: str = "", metrics: str | dict[str, float] = "",
             unhealthy: list[str] | None = None) -> list[Finding]:
    findings: list[Finding] = []
    for kind, rx, sev, fix in RULES:
        hits = rx.findall(logs)
        if not hits:
            continue
        m = rx.search(logs)
        ev = logs[m.start(): m.end() + 80].splitlines()[0]
        if kind == "nccl_collective_timeout":
            ranks = sorted({int(h[0]) for h in hits})
            ev = f"ranks {ranks} timed out in {hits[0][2]} (SeqNum {hits[0][1]}); first: {ev}"
        findings.append(Finding(kind, sev, ev[:400], fix))

    m = metrics if isinstance(metrics, dict) else parse_metrics(metrics)
    usage = m.get("vllm:gpu_cache_usage_perc")
    pre = m.get("vllm:num_preemptions_total", 0)
    waiting = m.get("vllm:num_requests_waiting", 0)
    if usage is not None and (usage > 0.95 or pre > 0):
        findings.append(Finding(
            "kv_cache_pressure", "warning",
            f"gpu_cache_usage_perc={usage:.2f}, preemptions={pre:.0f}, waiting={waiting:.0f}",
            ["KV cache is the bottleneck: add replicas, raise TP, or lower --max-num-seqs.",
             "Route by prefix affinity so shared system prompts hit the prefix cache."],
        ))
    for name in unhealthy or []:
        findings.append(Finding(
            "replica_unhealthy", "critical", f"{name} failed /health",
            ["Pull logs from every pod in that replica's group; a TP/PP group fails as one."],
        ))
    return findings


def to_dicts(fs: list[Finding]) -> list[dict]:
    return [asdict(f) for f in fs]
