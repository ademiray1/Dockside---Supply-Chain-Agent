"""Serving-topology planner: turn a reference design (model + accelerator + rack) into
numbers you can check before you burn GPU hours, and into launch args you can run.

Everything here is first-order arithmetic, deliberately simple enough to explain on a
whiteboard:

* weights per GPU  = params * bytes / (TP * PP)
* KV per token     = 2 (K and V) * layers * kv_heads * head_dim * bytes
  sharded by TP across kv heads (replicated when kv_heads < TP) and by PP across layers
* KV budget per GPU = mem * gpu_memory_utilization - weights - activation reserve
* decode step      ~ memory-bound: bytes read per GPU / effective HBM bandwidth
                     + TP all-reduce time (2 per layer) on the link the TP group spans
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

GiB = 1024**3


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float  # billions
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    max_context: int
    dtype_bytes: float = 2.0  # bf16

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def weight_bytes(self) -> float:
        return self.params_b * 1e9 * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        return 2 * self.layers * self.kv_heads * self.head_dim * self.dtype_bytes


@dataclass(frozen=True)
class GpuSpec:
    name: str
    mem_gib: float
    hbm_tbps: float | None  # TB/s; None = not publicly announced
    intra_node_gbps: float  # per-GPU scale-up bandwidth, GB/s (NVLink / Xe Link / ...)
    inter_node_gbps: float  # per-GPU scale-out bandwidth, GB/s (RoCE / IB NIC share)
    resource_name: str = "nvidia.com/gpu"
    note: str = ""


@dataclass(frozen=True)
class ClusterSpec:
    nodes: int
    gpus_per_node: int

    @property
    def total_gpus(self) -> int:
        return self.nodes * self.gpus_per_node


# Public figures, rounded. Where a vendor has not published a number it is None and the
# planner says so instead of inventing one.
MODELS: dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec("meta-llama/Llama-3.1-8B-Instruct", 8.0, 32, 4096, 32, 8, 131072),
    "qwen2.5-7b": ModelSpec("Qwen/Qwen2.5-7B-Instruct", 7.6, 28, 3584, 28, 4, 32768),
    "llama-3.1-70b": ModelSpec("meta-llama/Llama-3.1-70B-Instruct", 70.6, 80, 8192, 64, 8, 131072),
    "llama-3.1-405b": ModelSpec(
        "meta-llama/Llama-3.1-405B-Instruct", 405.0, 126, 16384, 128, 8, 131072
    ),
}

GPUS: dict[str, GpuSpec] = {
    "h100-80g": GpuSpec("NVIDIA H100 SXM 80GB", 80, 3.35, 450, 50),
    "b200-180g": GpuSpec("NVIDIA B200 180GB", 180, 8.0, 900, 50),
    "gaudi3-128g": GpuSpec(
        "Intel Gaudi 3 128GB", 128, 3.7, 150, 150, resource_name="habana.ai/gaudi",
        note="Gaudi 3 scale-out uses on-chip RoCE ports, so intra/inter node are similar.",
    ),
    "crescent-island-160g": GpuSpec(
        "Intel Crescent Island 160GB LPDDR5X", 160, None, 100, 50,
        resource_name="gpu.intel.com/xe",
        note="Announced inference GPU; bandwidth and link figures are placeholders "
        "until published. Re-run the plan on Day0 with measured numbers.",
    ),
}


@dataclass
class ServingPlan:
    model: str
    gpu: str
    tp: int
    pp: int
    replicas: int
    gpus_used: int
    gpu_memory_utilization: float
    max_model_len: int
    max_num_seqs: int
    weights_gib_per_gpu: float
    kv_gib_per_gpu: float
    kv_tokens_per_replica: int
    max_full_len_seqs: int
    tp_spans_nodes: bool
    pp_spans_nodes: bool
    est_decode_ms_per_token: float | None
    est_prefill_ms_per_1k_tokens: float | None
    est_tp_allreduce_ms_per_token: float
    fits: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def vllm_args(self, model_id: str) -> list[str]:
        return [
            "vllm", "serve", model_id,
            "--tensor-parallel-size", str(self.tp),
            "--pipeline-parallel-size", str(self.pp),
            "--gpu-memory-utilization", f"{self.gpu_memory_utilization:.2f}",
            "--max-model-len", str(self.max_model_len),
            "--max-num-seqs", str(self.max_num_seqs),
        ] + (["--distributed-executor-backend", "ray"] if self.pp_spans_nodes or self.tp_spans_nodes else [])


ACTIVATION_RESERVE_GIB = 4.0  # CUDA graphs, activations, sampler buffers (rule of thumb)
MBU = 0.7  # achievable fraction of peak HBM bandwidth in decode
MFU_PREFILL = 0.4
BF16_TFLOPS = {"h100-80g": 989, "b200-180g": 2250, "gaudi3-128g": 1835}


def _allreduce_ms(bytes_: float, n: int, gbps: float) -> float:
    """Ring all-reduce: each rank sends/receives 2*(n-1)/n of the buffer."""
    if n <= 1:
        return 0.0
    return (2 * (n - 1) / n) * bytes_ / (gbps * 1e9) * 1e3


def plan_serving(
    model: ModelSpec | str,
    gpu: GpuSpec | str,
    cluster: ClusterSpec,
    tp: int,
    pp: int = 1,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int | None = None,
    max_num_seqs: int = 256,
) -> ServingPlan:
    gpu_key = gpu if isinstance(gpu, str) else next((k for k, v in GPUS.items() if v == gpu), "custom")
    model_key = model if isinstance(model, str) else model.name
    m = MODELS[model] if isinstance(model, str) else model
    g = GPUS[gpu] if isinstance(gpu, str) else gpu
    max_model_len = max_model_len or min(m.max_context, 32768)
    warnings: list[str] = []

    per_replica = tp * pp
    if per_replica > cluster.total_gpus:
        raise ValueError(f"TP*PP={per_replica} exceeds {cluster.total_gpus} GPUs in the cluster")
    replicas = cluster.total_gpus // per_replica

    tp_spans_nodes = tp > cluster.gpus_per_node
    pp_spans_nodes = per_replica > cluster.gpus_per_node
    if tp_spans_nodes:
        warnings.append(
            f"TP={tp} > {cluster.gpus_per_node} GPUs/node: tensor-parallel all-reduces cross the "
            "scale-out fabric on every layer. Prefer TP within a node and PP across nodes."
        )
    if m.heads % tp:
        warnings.append(f"{m.heads} attention heads not divisible by TP={tp}; vLLM will refuse.")
    if m.layers % pp:
        warnings.append(f"{m.layers} layers not divisible by PP={pp}; stages will be unbalanced.")

    weights_gib = m.weight_bytes / (tp * pp) / GiB
    kv_shard = max(1, min(tp, m.kv_heads))  # kv heads replicate when TP > kv_heads
    if tp > m.kv_heads:
        warnings.append(f"TP={tp} > {m.kv_heads} KV heads: KV cache is replicated, not split.")
    kv_per_token_per_gpu = m.kv_bytes_per_token / kv_shard / pp
    budget_gib = g.mem_gib * gpu_memory_utilization - weights_gib - ACTIVATION_RESERVE_GIB
    kv_gib = max(0.0, budget_gib)
    kv_tokens = int(kv_gib * GiB / kv_per_token_per_gpu) if kv_gib > 0 else 0
    max_full = kv_tokens // max_model_len if max_model_len else 0

    fits = budget_gib > 0 and kv_tokens >= max_model_len
    if budget_gib <= 0:
        warnings.append(
            f"Weights ({weights_gib:.1f} GiB/GPU) + reserve exceed "
            f"{gpu_memory_utilization:.0%} of {g.mem_gib} GiB: will OOM at load. Raise TP/PP."
        )
    elif kv_tokens < max_model_len:
        warnings.append(
            f"KV cache holds {kv_tokens} tokens < max_model_len {max_model_len}: vLLM fails at "
            "startup. Lower --max-model-len or raise TP / gpu_memory_utilization."
        )
    elif max_full < max_num_seqs:
        warnings.append(
            f"Only {max_full} sequences fit at full context; with --max-num-seqs {max_num_seqs} "
            "expect preemption under long-context load. Lower --max-num-seqs or --max-model-len."
        )
    if gpu_memory_utilization > 0.95:
        warnings.append("gpu_memory_utilization > 0.95 leaves no headroom for fragmentation.")

    # TP: two all-reduces of a hidden-sized activation per layer per decoded token.
    link = g.inter_node_gbps if tp_spans_nodes else g.intra_node_gbps
    ar_ms = 2 * m.layers / pp * _allreduce_ms(m.hidden * m.dtype_bytes, tp, link)
    if pp > 1:
        ar_ms += (pp - 1) * m.hidden * m.dtype_bytes / (
            (g.inter_node_gbps if pp_spans_nodes else g.intra_node_gbps) * 1e9
        ) * 1e3

    decode_ms = prefill_ms = None
    if g.hbm_tbps:
        # Memory-bound decode: each stage reads its weight shard once per step. With PP a
        # single sequence still walks all stages in series.
        decode_ms = (weights_gib * GiB) / (g.hbm_tbps * 1e12 * MBU) * 1e3 * pp + ar_ms
    else:
        warnings.append(f"{g.name}: memory bandwidth not published; latency estimate skipped.")
    if gpu_key in BF16_TFLOPS:
        flops = 2 * m.params_b * 1e9 * 1000
        prefill_ms = flops / (BF16_TFLOPS[gpu_key] * 1e12 * MFU_PREFILL * tp * pp) * 1e3 * pp

    return ServingPlan(
        model=model_key, gpu=gpu_key, tp=tp, pp=pp, replicas=replicas,
        gpus_used=replicas * per_replica, gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len, max_num_seqs=max_num_seqs,
        weights_gib_per_gpu=round(weights_gib, 2), kv_gib_per_gpu=round(kv_gib, 2),
        kv_tokens_per_replica=kv_tokens, max_full_len_seqs=max_full,
        tp_spans_nodes=tp_spans_nodes, pp_spans_nodes=pp_spans_nodes,
        est_decode_ms_per_token=None if decode_ms is None else round(decode_ms, 2),
        est_prefill_ms_per_1k_tokens=None if prefill_ms is None else round(prefill_ms, 2),
        est_tp_allreduce_ms_per_token=round(ar_ms, 3), fits=fits, warnings=warnings,
    )


def recommend(model: str, gpu: str, cluster: ClusterSpec, **kw) -> list[ServingPlan]:
    """Enumerate power-of-two TP x PP layouts, best first.

    Ranking: fits > TP stays inside a node > fewest GPUs per replica (more replicas,
    more throughput) > PP divides the layers evenly > least PP (at equal GPUs, TP inside
    a node cuts per-token latency; PP only adds stages a token walks in series) > KV.
    """
    layers = MODELS[model].layers
    plans = []
    tps = [2**i for i in range(int(math.log2(cluster.total_gpus)) + 1)]
    for tp in tps:
        for pp in (1, 2, 4, 8):
            if tp * pp > cluster.total_gpus or MODELS[model].heads % tp:
                continue
            plans.append(plan_serving(model, gpu, cluster, tp, pp, **kw))
    plans.sort(key=lambda p: (not p.fits, p.tp_spans_nodes, p.tp * p.pp, layers % p.pp != 0,
                              p.pp, -p.kv_tokens_per_replica))
    return plans


@dataclass
class RlSplit:
    total_gpus: int
    train_gpus: int
    gen_gpus: int
    gen_plan: ServingPlan
    notes: list[str]


def rl_split(model: str, gpu: str, cluster: ClusterSpec, gen_nodes: int, gen_tp: int) -> RlSplit:
    """Disaggregated RL layout: dedicate whole nodes to vLLM rollout generation so
    generation never contends with the trainer for memory, e.g. 4x8 -> 24 train + 8 gen."""
    if gen_nodes >= cluster.nodes:
        raise ValueError("need at least one training node")
    gen_cluster = ClusterSpec(gen_nodes, cluster.gpus_per_node)
    gen = plan_serving(model, gpu, gen_cluster, gen_tp, gpu_memory_utilization=0.85)
    train = (cluster.nodes - gen_nodes) * cluster.gpus_per_node
    notes = [
        f"{gen.replicas} vLLM rollout replica(s) at TP={gen_tp} on {gen_nodes} node(s); "
        f"{train} GPUs left for FSDP/Megatron training.",
        "Weight sync trainer -> generator crosses the scale-out fabric each policy update; "
        "size NCCL timeouts for the full-model broadcast, not for a single layer.",
        "Keep generation gpu_memory_utilization <= 0.85 so long-context rollouts preempt "
        "instead of OOM-killing the engine.",
    ]
    return RlSplit(cluster.total_gpus, train, gen.gpus_used, gen, notes + gen.warnings)
