"""Export eval runs to Langfuse: traces, observations, scores and a golden dataset.

Uses Langfuse's public REST API directly (no SDK dependency):
  POST /api/public/ingestion        batched events: trace-create, generation-create,
                                    span-create, score-create
  POST /api/public/datasets         create the golden dataset
  POST /api/public/dataset-items    one item per task instance: input = prompt,
                                    expectedOutput = golden answer
  POST /api/public/dataset-run-items  link each trace to its dataset item under a run name,
                                    which is how Langfuse compares runs on the same dataset
Auth is HTTP basic with the project's public key / secret key.

Mapping of one episode:
  trace        task prompt -> final answer; session = eval run id; tags = split, task
  generation   one per model turn: model, token usage, latency, replica that served it
  span         one per tool call, child of the turn that requested it; level ERROR on failure
  scores       reward, correct, grounding_pass, and judge metrics when present

Without credentials the same events are written to a JSONL bundle that can be pushed
later, so an offline run still produces the exact payload.
"""

from __future__ import annotations

import base64
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx

NS = uuid.UUID("8f1d2c0e-6a0b-4c7e-9d55-2b8e5f0a7c11")


def _id(*parts) -> str:
    return str(uuid.uuid5(NS, "/".join(str(p) for p in parts)))


def _ts(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


def _ev(kind: str, body: dict, ts: str) -> dict:
    return {"id": str(uuid.uuid4()), "type": kind, "timestamp": ts, "body": body}


def build_batch(run_id: str, trajs: list[dict]) -> list[dict]:
    events = []
    for i, t in enumerate(trajs):
        tid = _id(run_id, i)
        start = t.get("started_at") or 0.0
        events.append(_ev("trace-create", {
            "id": tid, "name": f"wms.{t['task_id']}", "timestamp": _ts(start), "sessionId": run_id,
            "input": t["prompt"], "output": t["answer"], "tags": [t["split"], t["task_id"]],
            "metadata": {"seed": t["seed"], "stop": t["stop"], "model": t.get("model")}}, _ts(start)))
        clock = start
        tool_msgs = [m for m in t["messages"] if m.get("role") == "tool"]
        k = 0
        for turn in t["turns"]:
            gid = _id(run_id, i, "turn", turn["turn"])
            end = clock + turn.get("latency_s", 0)
            events.append(_ev("generation-create", {
                "id": gid, "traceId": tid, "name": f"turn-{turn['turn']}", "model": t.get("model"),
                "startTime": _ts(clock), "endTime": _ts(end),
                "usage": {"input": turn.get("prompt_tokens", 0), "output": turn.get("completion_tokens", 0),
                          "total": turn.get("prompt_tokens", 0) + turn.get("completion_tokens", 0),
                          "unit": "TOKENS"},
                "metadata": {"replica": turn.get("replica"), "path": turn.get("path"),
                             "prefix_hit": turn.get("prefix_hit"), "finish_reason": turn.get("finish_reason")},
                "level": "ERROR" if turn.get("status", 200) != 200 else "DEFAULT"}, _ts(clock)))
            for c in turn.get("tool_calls", []):
                out = json.loads(tool_msgs[k]["content"]) if k < len(tool_msgs) else {}
                k += 1
                events.append(_ev("span-create", {
                    "id": _id(run_id, i, "tool", k), "traceId": tid, "parentObservationId": gid,
                    "name": f"tool.{c['name']}", "startTime": _ts(end), "endTime": _ts(end),
                    "input": c["arguments"], "output": out,
                    "level": "ERROR" if c.get("error") else "DEFAULT",
                    "statusMessage": c.get("error")}, _ts(end)))
            clock = end
        sc = t["score"]
        scores = {"reward": sc["reward"], "correct": float(sc["correct"]),
                  "grounding_pass": float(sc["grounding"]["pass"])}
        scores.update({k2: v for k2, v in (t.get("judge") or {}).items() if isinstance(v, (int, float))})
        for name, value in scores.items():
            events.append(_ev("score-create", {
                "id": _id(run_id, i, "score", name), "traceId": tid, "name": name, "value": value,
                "dataType": "NUMERIC",
                "comment": ",".join(sc["grounding"]["fails"]) if name == "grounding_pass" else None},
                _ts(clock)))
    return events


def dataset_items(dataset: str, trajs: list[dict]) -> list[dict]:
    """Golden dataset: one item per (task, seed, split), expected output = golden answer."""
    seen, items = set(), []
    for t in trajs:
        key = (t["task_id"], t["seed"], t["split"])
        if key in seen:
            continue
        seen.add(key)
        items.append({"id": _id(dataset, *key), "datasetName": dataset, "input": t["prompt"],
                      "expectedOutput": t["score"]["golden"],
                      "metadata": {"task_id": t["task_id"], "seed": t["seed"], "split": t["split"]}})
    return items


def write_bundle(path: Path, run_id: str, trajs: list[dict], dataset: str) -> dict:
    batch, items = build_batch(run_id, trajs), dataset_items(dataset, trajs)
    path.write_text(json.dumps({"run_id": run_id, "dataset": dataset, "ingestion": batch,
                                "dataset_items": items}), encoding="utf-8")
    return {"events": len(batch), "dataset_items": len(items), "path": str(path)}


async def push(host: str, public_key: str, secret_key: str, run_id: str, trajs: list[dict],
               dataset: str, client: httpx.AsyncClient | None = None, chunk: int = 200) -> dict:
    auth = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    c = client or httpx.AsyncClient(base_url=host, timeout=30)
    c.headers["authorization"] = f"Basic {auth}"
    batch, items = build_batch(run_id, trajs), dataset_items(dataset, trajs)
    errors = 0
    try:
        for i in range(0, len(batch), chunk):
            r = await c.post("/api/public/ingestion", json={"batch": batch[i:i + chunk]})
            r.raise_for_status()
            errors += len(r.json().get("errors", []))
        (await c.post("/api/public/datasets", json={"name": dataset})).raise_for_status()
        for it in items:
            (await c.post("/api/public/dataset-items", json=it)).raise_for_status()
        for i, t in enumerate(trajs):
            item_id = _id(dataset, t["task_id"], t["seed"], t["split"])
            (await c.post("/api/public/dataset-run-items", json={
                "runName": run_id, "datasetItemId": item_id, "traceId": _id(run_id, i)})).raise_for_status()
    finally:
        if client is None:
            await c.aclose()
    return {"events": len(batch), "ingestion_errors": errors, "dataset_items": len(items),
            "run_items": len(trajs)}
