# Glossary

Plain definitions of every term used in Dockside, grouped by topic.

## Serving and hardware

| Term | Meaning |
|---|---|
| **vLLM** | Open-source LLM inference engine. Serves open-weight models behind an OpenAI-compatible API with continuous batching and PagedAttention. The name has no official expansion; the "v" is usually read as "virtual", after its virtual-memory-style KV cache. Hosted APIs (Azure OpenAI and similar) run their own serving stack; you only run vLLM when you self-host a model. |
| **Inference / serving** | Running a trained model to answer requests, as opposed to training it. |
| **Replica** | One complete copy of the model able to answer requests on its own; may span many GPUs. |
| **Tensor parallel (TP)** | Split every layer's weight matrices across GPUs; GPUs exchange partial results with an all-reduce twice per layer per token. Needs the fastest link (inside a node). |
| **Pipeline parallel (PP)** | Give each GPU group a contiguous slice of layers; activations pass stage to stage. Tolerates slower links (across nodes). |
| **All-reduce** | Collective operation: every GPU contributes a buffer and ends up with the sum. Ring all-reduce moves `2(n-1)/n` of the buffer per GPU. |
| **NCCL** | NVIDIA's collective communication library (all-reduce, broadcast). Its watchdog kills a collective that does not finish within the timeout. Intel's equivalent is oneCCL. |
| **Scale-up / scale-out** | Scale-up link: GPU to GPU inside a node or rack domain (NVLink, Xe Link). Scale-out: between nodes over the network (InfiniBand, RoCE Ethernet). |
| **HBM** | High-bandwidth memory on the accelerator. Decode speed is mostly limited by how fast weights stream out of it. |
| **KV cache** | Stored attention keys and values for every token already processed, so each new token does not recompute the past. Its size limits how many conversations a replica holds at once. |
| **PagedAttention** | vLLM's way of storing KV cache in fixed-size blocks, like virtual memory pages, so memory is not wasted on padding. |
| **Prefill / decode** | Prefill processes the whole prompt in parallel (compute bound). Decode then generates one token at a time (memory bound). |
| **Continuous batching** | The server adds and removes sequences from the running batch every step instead of waiting for a whole batch to finish. |
| **Preemption** | When KV cache runs out, the server pauses or evicts sequences and resumes them later. Shows up as latency spikes. |
| **Prefix caching** | Reusing the KV cache of a prompt prefix seen before (same system prompt, same conversation so far). |
| **Prefix affinity / cache-aware routing** | Sending a request to the replica that already holds its prefix in cache. |
| **TTFT** | Time to first token: queueing + prefill. |
| **ITL** | Inter-token latency: time between streamed tokens (decode speed). |
| **E2E latency** | Whole request time. |
| **gpu_memory_utilization** | Fraction of GPU memory vLLM may use for weights + KV cache. |
| **max_model_len / max_num_seqs** | Longest context accepted / most sequences in a batch. |
| **LeaderWorkerSet (LWS)** | Kubernetes API for multi-pod groups that live and die together: one leader, N workers. Used for multinode vLLM. |
| **Ray** | Distributed runtime vLLM uses to place workers across nodes. |
| **StatefulSet / headless Service** | Kubernetes workload with stable pod names (`gym-0.gym`) instead of one load-balanced address. |
| **Liveness / readiness probe** | Kubernetes health checks: readiness removes a pod from traffic, liveness restarts it. |
| **PriorityClass** | Kubernetes scheduling priority, so serving pods preempt batch jobs. |
| **Image digest pinning** | Referencing a container image by its content hash (`@sha256:...`) so the same bits are pulled every time. |
| **Day0** | The day new hardware, drivers or a model release lands; Day0 support means it works on day one. |
| **Crescent Island** | Intel's announced inference GPU (160 GB LPDDR5X). Bandwidth figures are not published, so Dockside does not estimate its latency. |

## Agents, evaluation, training

| Term | Meaning |
|---|---|
| **Agent** | An LLM in a loop that can call tools (functions) and act on their results until it answers. |
| **Function / tool calling** | The model returns a structured request to run a named function with JSON arguments instead of plain text. |
| **MCP** | Model Context Protocol: a standard way to expose tools and data to agents. Dockside's tools follow the OpenAI function format; the same tools could be served over MCP. |
| **Gym / environment** | Something an agent acts on that can be reset and that returns observations and a score. |
| **Episode / rollout / trajectory** | One full attempt at a task; a rollout is generating one; the trajectory is its recorded messages and actions. |
| **Golden dataset / golden answer** | Questions with known correct answers used to score a model. |
| **Verifiable reward** | A score computed by checking the outcome (database state, exact answer), not by asking a model. |
| **Grounding / faithfulness / groundedness** | Whether every claim in the answer is supported by the evidence the agent actually retrieved. Its failure is hallucination. |
| **Answer relevance** | Whether the answer addresses the question asked. |
| **Context relevance / precision** | Whether the retrieved evidence was the right evidence (more relevant in RAG). |
| **Coherence** | Whether the answer is well formed and logically consistent. |
| **Toxicity / bias** | Harmful or insulting language / unfair generalisations about groups. |
| **LLM-as-judge** | Using a model with a rubric to score another model's output. Useful for soft qualities; less reliable than verifiable checks. |
| **Promote / discard gate** | Automatic decision whether a new model, prompt or policy may replace the current one. |
| **Regression** | A metric getting worse than a baseline run. |
| **Contamination / leakage** | Eval examples (or near copies) present in training data, inflating scores. |
| **SFT** | Supervised fine-tuning: train on example conversations to imitate. |
| **LoRA / PEFT** | Parameter-efficient fine-tuning: train small adapter matrices instead of all weights. |
| **RL / GRPO** | Reinforcement learning; Group Relative Policy Optimization samples a group of answers per prompt and pushes the policy toward the better-scoring ones. Needs fast rollout generation, which is a serving workload. |
| **Langfuse** | Open-source LLM observability: traces, observations (generations, spans), scores, datasets. |
| **Trace / generation / span / score** | Langfuse objects: one request flow / one model call / one non-model step such as a tool call / a metric attached to a trace. |

## Warehouse (supply chain)

| Term | Meaning |
|---|---|
| **WMS** | Warehouse Management System: tracks stock, orders, picking and shipping in a distribution center. |
| **SKU / item** | One sellable product. |
| **Shipment line** | One item on one customer's shipment. |
| **Allocation** | Reserving on-hand stock for a shipment line. |
| **Short / shortage** | A line that could not be fully allocated (allocated < ordered). |
| **Wave** | A batch of shipments released to the floor together. |
| **Inbound trailer** | A truck bringing stock in; ETA = expected arrival. |
| **Rebalance / reallocation** | Moving allocated stock from one line to another, e.g. from store orders to e-commerce. |
| **STORE vs ECOM channel** | Replenishment of retail stores vs direct-to-consumer e-commerce orders. |
| **Days of cover, reorder point, safety stock** | Stock / daily demand; the level that triggers a new order (demand x lead time + safety stock); buffer against variability. |
