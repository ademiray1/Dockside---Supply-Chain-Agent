"""A CPU-only stand-in for one vLLM engine (one replica spanning TP x PP GPUs).

It speaks the same OpenAI-compatible contract and exports the same Prometheus series
names as vLLM, so the router, conformance suite, benchmark and diagnosis tools can be
built and tested on a laptop or a clean CI cluster, then pointed at real vLLM unchanged.

Timing and KV capacity come from the planner (see `dockside plan --emit env`), so the
simulator behaves like the topology you planned: decode latency per token, prefill cost,
a finite KV cache that queues and preempts, and 400s for prompts that cannot fit.

Fault injection (FAULT env var) reproduces failures that only show up at multinode scale:
  collective_timeout  a peer rank stops answering: requests hang, NCCL watchdog log line,
                      /health goes 503 (what a stuck all-reduce looks like from outside)
  kv_oom              engine hits CUDA OOM on a large batch and returns 500
  slow                one straggler rank: every step is 5x slower
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

log = logging.getLogger("dockside.worker")

WORDS = ["rack", "scale", "fabric", "tensor", "pipeline", "replica", "shard", "token", "cache", "prefill", "decode", "collective", "allreduce", "node", "gpu", "kernel", "batch", "stream", "latency", "throughput", "topology"]


@dataclass
class EngineConfig:
    model: str = "sim/llama-3.1-8b"
    replica_id: str = "replica-0"
    tp: int = 1
    pp: int = 1
    kv_capacity_tokens: int = 200_000
    max_model_len: int = 8192
    max_num_seqs: int = 64
    decode_ms_per_token: float = 8.0
    prefill_ms_per_1k: float = 40.0
    speed_scale: float = 1.0  # <1 = faster than real time (CI), >1 = slower
    fault: str = "none"
    fault_after: int = 0  # healthy requests served before the fault triggers
    scm_oracle: str = "off"  # off | right | wrong: answer supply-chain scenarios (see dockside.scm)
    agent_policy: str = "expert"  # expert | sloppy: scripted tool-calling (see dockside.wms.policy)

    @classmethod
    def from_env(cls) -> EngineConfig:
        e = os.environ.get
        # FAULT_REPLICA scopes a fault to one pod when replicas share a ConfigMap/env.
        target = e("FAULT_REPLICA")
        fault = e("FAULT", cls.fault) if not target or target == e("REPLICA_ID") else "none"
        return cls(
            model=e("MODEL_NAME", cls.model),
            replica_id=e("REPLICA_ID", cls.replica_id),
            tp=int(e("TP", cls.tp)),
            pp=int(e("PP", cls.pp)),
            kv_capacity_tokens=int(e("KV_CAPACITY_TOKENS", cls.kv_capacity_tokens)),
            max_model_len=int(e("MAX_MODEL_LEN", cls.max_model_len)),
            max_num_seqs=int(e("MAX_NUM_SEQS", cls.max_num_seqs)),
            decode_ms_per_token=float(e("DECODE_MS_PER_TOKEN", cls.decode_ms_per_token)),
            prefill_ms_per_1k=float(e("PREFILL_MS_PER_1K", cls.prefill_ms_per_1k)),
            speed_scale=float(e("SPEED_SCALE", cls.speed_scale)),
            fault=fault,
            fault_after=int(e("FAULT_AFTER", cls.fault_after)),
            scm_oracle=e("SCM_ORACLE", cls.scm_oracle),
            agent_policy=e("AGENT_POLICY", cls.agent_policy),
        )


@dataclass
class EngineState:
    running: int = 0
    waiting: int = 0
    kv_used: int = 0
    served: int = 0
    prompt_tokens: int = 0
    gen_tokens: int = 0
    preemptions: int = 0
    ttft_sum: float = 0.0
    ttft_count: int = 0
    e2e_sum: float = 0.0
    e2e_count: int = 0
    faulted: bool = False
    seq: int = 0
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)


class Message(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=64, ge=1)
    stream: bool = False
    temperature: float = 0.0
    stream_options: dict | None = None
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None


class FaultReq(BaseModel):
    fault: str = "none"


class PolicyReq(BaseModel):
    policy: str = "expert"


def count_tokens(text: str) -> int:
    # ~4 chars per token, the usual back-of-envelope for English BPE tokenizers.
    return max(1, len(text) // 4)


def det_tokens(prompt: str, n: int) -> list[str]:
    """Deterministic output: same prompt -> same text, so CI can assert on it."""
    h = hashlib.sha256(prompt.encode()).digest()
    return [WORDS[(h[i % len(h)] + i) % len(WORDS)] + " " for i in range(n)]


def build_app(cfg: EngineConfig | None = None) -> FastAPI:
    cfg = cfg or EngineConfig.from_env()
    st = EngineState()
    app = FastAPI(title=f"dockside sim engine ({cfg.replica_id})")
    app.state.cfg, app.state.st = cfg, st

    def step_ms() -> float:
        # Batched decode gets a little slower per sequence as the batch grows.
        slow = 5.0 if cfg.fault == "slow" else 1.0
        return cfg.decode_ms_per_token * (1 + 0.01 * st.running) * slow * cfg.speed_scale

    def maybe_fault() -> None:
        if cfg.fault in ("none", "slow") or st.served < cfg.fault_after:
            return
        if not st.faulted:
            st.faulted = True
            if cfg.fault == "collective_timeout":
                rank = cfg.tp * cfg.pp - 1
                log.error(
                    "[Rank %d] Watchdog caught collective operation timeout: "
                    "WorkNCCL(SeqNum=%d, OpType=ALLREDUCE, NumelIn=%d, NumelOut=%d, "
                    "Timeout(ms)=600000) ran for 600012 milliseconds before timing out.",
                    rank, 4096 + st.served, 8192, 8192,
                )
            elif cfg.fault == "kv_oom":
                log.error(
                    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. "
                    "GPU 0 has a total capacity of 79.10 GiB of which 1.12 GiB is free."
                )
        if cfg.fault == "kv_oom":
            raise HTTPException(500, "engine error: CUDA out of memory")

    async def admit(need: int) -> None:
        async with st.cond:
            st.waiting += 1
            try:
                while st.running >= cfg.max_num_seqs or st.kv_used + need > cfg.kv_capacity_tokens:
                    if st.running == 0:  # cannot ever fit alongside nothing -> preempt-loop
                        break
                    st.preemptions += st.kv_used + need > cfg.kv_capacity_tokens
                    await st.cond.wait()
            finally:
                st.waiting -= 1
            st.running += 1
            st.kv_used += need

    async def release(need: int) -> None:
        async with st.cond:
            st.running -= 1
            st.kv_used -= need
            st.served += 1
            st.cond.notify_all()

    @app.get("/health")
    async def health():
        if st.faulted and cfg.fault == "collective_timeout":
            return JSONResponse({"status": "unhealthy", "reason": "collective timeout"}, 503)
        return {"status": "ok", "replica": cfg.replica_id}

    @app.post("/admin/fault")
    async def set_fault(req: FaultReq):
        """Demo control: inject or clear a fault at runtime (simulator only)."""
        if req.fault not in ("none", "collective_timeout", "kv_oom", "slow"):
            raise HTTPException(400, f"unknown fault {req.fault!r}")
        cfg.fault, cfg.fault_after, st.faulted = req.fault, 0, False
        if req.fault == "collective_timeout":
            maybe_fault()  # a peer rank is already stuck: /health goes 503 right away
        return {"replica": cfg.replica_id, "fault": cfg.fault}

    @app.post("/admin/policy")
    async def set_policy(req: PolicyReq):
        """Demo control: switch the scripted tool-calling policy (simulator only)."""
        if req.policy not in ("expert", "sloppy"):
            raise HTTPException(400, f"unknown policy {req.policy!r}")
        cfg.agent_policy = req.policy
        return {"replica": cfg.replica_id, "policy": cfg.agent_policy}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": cfg.model, "object": "model", "owned_by": "dockside-sim",
                      "max_model_len": cfg.max_model_len}],
        }

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, request: Request):
        if req.model and req.model != cfg.model:
            raise HTTPException(404, f"model {req.model!r} not served here")
        prompt = "\n".join((m.content or "") + (json.dumps(m.tool_calls) if m.tool_calls else "")
                           for m in req.messages)
        p_tok = count_tokens(prompt)
        if p_tok + req.max_tokens > cfg.max_model_len:
            raise HTTPException(
                400,
                f"This model's maximum context length is {cfg.max_model_len} tokens. "
                f"However, you requested {p_tok + req.max_tokens} tokens.",
            )
        maybe_fault()
        if st.faulted and cfg.fault == "collective_timeout":
            await asyncio.sleep(3600)  # hangs, like a rank stuck in an all-reduce

        need = p_tok + req.max_tokens
        t0 = time.perf_counter()
        await admit(need)
        rid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        toks = det_tokens(prompt, req.max_tokens)
        tool_calls = None
        if req.tools:
            from ..wms.policy import POLICIES

            act = POLICIES.get(cfg.agent_policy, POLICIES["expert"])(
                [m.model_dump(exclude_none=True) for m in req.messages])
            tool_calls = act.get("tool_calls")
            text = act.get("content") or json.dumps(tool_calls)
            toks = [w + " " for w in text.split()][: req.max_tokens] or [""]
        if cfg.scm_oracle != "off":
            from ..scm import oracle_reply

            reply = oracle_reply(prompt, cfg.scm_oracle)
            if reply:  # a stand-in for a real model's answer; real vLLM does not need this
                toks = [w + " " for w in reply.split()][: req.max_tokens]

        async def prefill() -> None:
            await asyncio.sleep(cfg.prefill_ms_per_1k * p_tok / 1000 * cfg.speed_scale / 1000)

        def record(ttft: float) -> None:
            st.prompt_tokens += p_tok
            st.gen_tokens += len(toks)
            st.ttft_sum += ttft
            st.ttft_count += 1
            st.e2e_sum += time.perf_counter() - t0
            st.e2e_count += 1

        usage = {"prompt_tokens": p_tok, "completion_tokens": len(toks),
                 "total_tokens": p_tok + len(toks)}
        headers = {"x-dockside-replica": cfg.replica_id}

        if not req.stream:
            try:
                await prefill()
                ttft = time.perf_counter() - t0
                await asyncio.sleep(step_ms() * len(toks) / 1000)
                record(ttft)
            finally:
                await release(need)
            message = {"role": "assistant", "content": "".join(toks)}
            finish = "length"
            if req.tools:
                finish = "tool_calls" if tool_calls else "stop"
                message = {"role": "assistant", "content": None if tool_calls else act["content"],
                           **({"tool_calls": tool_calls} if tool_calls else {})}
            body = {
                "id": rid, "object": "chat.completion", "created": created, "model": cfg.model,
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": usage,
            }
            return JSONResponse(body, headers=headers)

        async def sse():
            try:
                await prefill()
                ttft = None
                for i, t in enumerate(toks):
                    if i:
                        await asyncio.sleep(step_ms() / 1000)
                    delta = {"role": "assistant", "content": t} if i == 0 else {"content": t}
                    chunk = {"id": rid, "object": "chat.completion.chunk", "created": created,
                             "model": cfg.model,
                             "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    yield f"data: {json.dumps(chunk)}\n\n"
                last = {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": cfg.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
                if req.stream_options and req.stream_options.get("include_usage"):
                    last["usage"] = usage
                yield f"data: {json.dumps(last)}\n\n"
                yield "data: [DONE]\n\n"
                record(ttft or 0.0)
            finally:
                await release(need)

        return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)

    @app.get("/metrics")
    async def metrics():
        lbl = f'model_name="{cfg.model}",replica="{cfg.replica_id}"'
        usage = st.kv_used / cfg.kv_capacity_tokens if cfg.kv_capacity_tokens else 0
        lines = [
            "# TYPE vllm:num_requests_running gauge",
            f"vllm:num_requests_running{{{lbl}}} {st.running}",
            "# TYPE vllm:num_requests_waiting gauge",
            f"vllm:num_requests_waiting{{{lbl}}} {st.waiting}",
            "# TYPE vllm:gpu_cache_usage_perc gauge",
            f"vllm:gpu_cache_usage_perc{{{lbl}}} {usage:.4f}",
            "# TYPE vllm:num_preemptions_total counter",
            f"vllm:num_preemptions_total{{{lbl}}} {st.preemptions}",
            "# TYPE vllm:prompt_tokens_total counter",
            f"vllm:prompt_tokens_total{{{lbl}}} {st.prompt_tokens}",
            "# TYPE vllm:generation_tokens_total counter",
            f"vllm:generation_tokens_total{{{lbl}}} {st.gen_tokens}",
            "# TYPE vllm:time_to_first_token_seconds summary",
            f"vllm:time_to_first_token_seconds_sum{{{lbl}}} {st.ttft_sum:.6f}",
            f"vllm:time_to_first_token_seconds_count{{{lbl}}} {st.ttft_count}",
            "# TYPE vllm:e2e_request_latency_seconds summary",
            f"vllm:e2e_request_latency_seconds_sum{{{lbl}}} {st.e2e_sum:.6f}",
            f"vllm:e2e_request_latency_seconds_count{{{lbl}}} {st.e2e_count}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(build_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))


if __name__ == "__main__":
    main()
