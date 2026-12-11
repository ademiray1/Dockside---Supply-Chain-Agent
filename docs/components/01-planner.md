# 1. Topology planner

**Code:** `dockside/planner.py` · **CLI:** `dockside plan`, `dockside rl-split` · **Tests:** `tests/test_planner.py`

## What it is

A calculator that answers "how should this model run on this rack?" before anyone spends
GPU hours. Input: a model (Llama-3.1-8B/70B/405B, Qwen2.5-7B), an accelerator (H100,
B200, Gaudi 3, Crescent Island) and a rack shape (nodes x GPUs per node). Output: every
sensible tensor-parallel x pipeline-parallel layout, ranked, with memory, KV cache and
latency estimates, warnings, the exact `vllm serve` command and a Kubernetes manifest.

## Why it exists

A large model does not fit on one GPU, and the way you split it decides cost and latency:

* **Tensor parallel (TP)** splits every layer's matrices across GPUs. Each layer needs two
  all-reduce operations per token (after attention and after the MLP), so TP wants the
  fastest link: GPUs inside one node (NVLink, Xe Link).
* **Pipeline parallel (PP)** gives each GPU group a slice of the layers. Activations pass
  stage to stage once per token, so PP tolerates the slower link between nodes.
* Whatever memory is left after weights becomes **KV cache**, which decides how many
  conversations a replica can hold at once.

Getting this wrong shows up as OOM at load, startup failure ("KV cache smaller than
max_model_len"), heavy preemption, or slow tokens because TP crosses nodes.

## How it works under the hood

All first-order arithmetic, explainable on a whiteboard:

| Quantity | Formula |
|---|---|
| Weights per GPU | `params x bytes_per_param / (TP x PP)` |
| KV bytes per token (whole model) | `2 (K and V) x layers x kv_heads x head_dim x bytes` |
| KV per token per GPU | divided by `min(TP, kv_heads)` (KV heads replicate when TP > kv_heads) and by PP |
| KV budget per GPU | `mem x gpu_memory_utilization - weights - 4 GiB activation reserve` |
| KV tokens per replica | `budget / KV-per-token-per-GPU` |
| Sequences at full context | `KV tokens / max_model_len` |
| Ring all-reduce time | `2 (n-1)/n x bytes / link_bandwidth` |
| TP cost per token | `2 x layers/PP x allreduce(hidden x bytes)` on intra-node or inter-node link |
| Decode ms/token | memory bound: `weight bytes per GPU / (HBM bandwidth x 0.7)` x PP + TP cost |
| Prefill ms per 1k tokens | `2 x params x 1000 FLOPs / (peak bf16 x 0.4 x GPUs)` |

`recommend()` enumerates power-of-two TP and PP in {1,2,4,8}, drops layouts where heads
are not divisible by TP, and sorts by: fits > TP stays inside a node > fewest GPUs per
replica (more replicas = more throughput) > PP divides layers evenly > less PP > more KV.

Warnings it raises: TP crossing nodes, heads not divisible by TP, KV replication when
TP > KV heads, OOM at load, KV smaller than max_model_len, too few full-context sequences
for `--max-num-seqs` (expect preemption), utilisation above 0.95.

**Honesty rule:** where a vendor has not published a number (Crescent Island HBM
bandwidth), the field is `None` and the planner skips the estimate and says so. It never
invents a figure.

### RL split

`rl_split()` lays out disaggregated reinforcement learning: whole nodes for vLLM rollout
generation, the rest for training (for example 4x8 B200 -> 24 training GPUs + 8 generation
GPUs). It plans the generation side with `gpu_memory_utilization=0.85` so long rollouts
preempt instead of OOM-killing the engine, and notes that weight sync from trainer to
generator crosses the scale-out fabric every policy update (size NCCL timeouts for a
full-model broadcast).

## Interfaces

```
dockside plan --model llama-3.1-70b --gpu h100-80g --nodes 2 --gpus-per-node 8
dockside plan ... --emit json | k8s | env
dockside rl-split --model llama-3.1-8b --gpu b200-180g --nodes 4 --gen-nodes 1 --gen-tp 2
```

`--emit env` produces the timing and KV capacity the engine simulator uses, so the
simulated fleet behaves like the topology you planned.

## Limits

First-order model: no kernel-level effects, no speculative decoding, no quantisation
beyond the dtype you pass. It is for picking a layout and catching mistakes, then you
measure on real hardware with `dockside bench`.
