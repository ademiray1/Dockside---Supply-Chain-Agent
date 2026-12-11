"""The operator agent: an OpenAI function-calling loop between a model and the warehouse.

    messages = [system, user]
    repeat up to max_turns:
        reply = POST /v1/chat/completions {messages, tools}
        if reply has tool_calls: run each on the environment, append results as role=tool
        else: reply.content is the final answer -> stop

Works against anything that speaks the OpenAI chat API with tools: the router in front of
simulated engines, a `vllm serve` with a tool-call parser enabled, or a hosted API.
Every model turn records latency, token usage and which replica served it, because an
agent's cost is the sum of its turns and each turn re-sends the whole growing context.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import httpx


@dataclass
class Trajectory:
    task_id: str
    seed: int
    split: str
    prompt: str
    answer: str = ""
    stop: str = ""                       # final | max_turns | model_error
    turns: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    score: dict = field(default_factory=dict)
    seconds: float = 0.0
    started_at: float = 0.0              # epoch seconds, for tracing exports
    judge: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


async def run_episode(model: httpx.AsyncClient, model_name: str, env, max_turns: int = 6,
                      max_tokens: int = 512) -> Trajectory:
    info = env.info
    tr = Trajectory(info["task_id"], info["seed"], info["split"], info["prompt"])
    msgs: list[dict] = [{"role": "system", "content": info["system"]},
                        {"role": "user", "content": info["prompt"]}]
    t_start = time.perf_counter()
    tr.started_at = time.time()
    for turn in range(max_turns):
        t0 = time.perf_counter()
        r = await model.post("/v1/chat/completions", json={
            "model": model_name, "messages": msgs, "tools": info["tools"], "tool_choice": "auto",
            "temperature": 0, "max_tokens": max_tokens})
        rec = {"turn": turn, "latency_s": round(time.perf_counter() - t0, 4), "status": r.status_code,
               "replica": r.headers.get("x-dockside-replica", ""),
               "path": r.headers.get("x-dockside-path", ""),
               "prefix_hit": r.headers.get("x-dockside-prefix-hit") == "true"}
        if r.status_code != 200:
            rec["error"] = r.text[:300]
            tr.turns.append(rec)
            tr.stop = "model_error"
            break
        body = r.json()
        msg = body["choices"][0]["message"]
        usage = body.get("usage") or {}
        rec.update(prompt_tokens=usage.get("prompt_tokens", 0),
                   completion_tokens=usage.get("completion_tokens", 0),
                   finish_reason=body["choices"][0].get("finish_reason"))
        calls = msg.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": msg.get("content"),
                     **({"tool_calls": calls} if calls else {})})
        if not calls:
            tr.answer, tr.stop = msg.get("content") or "", "final"
            tr.turns.append(rec)
            break
        rec["tool_calls"] = []
        for tc in calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
                out = await env.call(name, args)
            except json.JSONDecodeError:
                args, out = {}, {"error": "arguments are not valid JSON"}
            rec["tool_calls"].append({"name": name, "arguments": args, "error": out.get("error")})
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(out)})
        tr.turns.append(rec)
    else:
        tr.stop = "max_turns"
    tr.seconds = round(time.perf_counter() - t_start, 4)
    tr.messages = msgs
    tr.score = await env.score(tr.answer)
    return tr
