"""Turn good trajectories into supervised fine-tuning (SFT) data for tool-calling.

Only episodes that are worth imitating are kept:
  reward == 1 (right answer or right end state), grounding passed, stopped on a final
  answer, and from the TRAIN split. Eval-split episodes are refused outright, because
  training on them would make later eval scores meaningless.

Output is OpenAI chat fine-tuning JSONL: {"messages": [...], "tools": [...]}, with the
assistant tool calls and tool results kept in order, so the model learns when to call
which tool and how to answer from the results. A deterministic hash split gives a small
validation file. Duplicate (task, seed) episodes are dropped.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .tools import TOOL_SCHEMAS


def keep(t: dict) -> tuple[bool, str]:
    if t["split"] != "train":
        return False, "eval_split_refused"
    if t["stop"] != "final":
        return False, "no_final_answer"
    if not t["score"]["grounding"]["pass"]:
        return False, "grounding_fail"
    if t["score"]["reward"] < 1.0:
        return False, "wrong"
    return True, "kept"


def export(trajs: list[dict], out_dir: Path, val_fraction: float = 0.1) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen, counts = set(), {}
    train, val = [], []
    for t in trajs:
        ok, why = keep(t)
        key = (t["task_id"], t["seed"])
        if ok and key in seen:
            ok, why = False, "duplicate"
        counts[why] = counts.get(why, 0) + 1
        if not ok:
            continue
        seen.add(key)
        rec = {"messages": t["messages"], "tools": TOOL_SCHEMAS,
               "metadata": {"task_id": t["task_id"], "seed": t["seed"], "split": t["split"]}}
        h = int(hashlib.sha256(f"{key}".encode()).hexdigest(), 16) % 1000
        (val if h < val_fraction * 1000 else train).append(rec)
    for name, recs in (("train.jsonl", train), ("val.jsonl", val)):
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    return {"train": len(train), "val": len(val), "reasons": counts, "dir": str(out_dir)}
