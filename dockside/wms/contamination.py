"""Contamination guard: prove the eval set did not leak into training data.

If eval examples (or near copies) are in the training data, eval scores measure memory,
not skill. Four checks, all must be zero to pass:

  split_labels      every training record is from the train split, every eval episode from eval
  entity_overlap    no entity ID (CUST/ITEM/WAVE/SL/SH/TRL) appears in both sets.
                    The generator draws train and eval IDs from disjoint ranges, so this
                    catches someone mixing splits by hand
  exact_prompts     no user prompt is identical across the sets
  near_duplicates   no pair of prompts has word 3-gram Jaccard similarity >= threshold

Reported, not gated: template_overlap, the number of eval phrasings that also appear in
training once IDs are masked. Train and eval use different phrasings on purpose, so this
should be 0, and a non-zero value means eval tests recall of wording, not generalisation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .grounding import ID_RE


def _user(rec: dict) -> str:
    msgs = rec.get("messages") or []
    return next((m["content"] for m in msgs if m.get("role") == "user"), rec.get("prompt", ""))


def _all_text(rec: dict) -> str:
    return json.dumps(rec.get("messages") or rec.get("prompt", ""))


def _grams(s: str, n: int = 3) -> set[tuple]:
    w = re.findall(r"\w+", s.lower())
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def _mask(s: str) -> str:
    return re.sub(r"\d+", "#", ID_RE.sub("<ID>", s)).strip().lower()


def check(train: list[dict], evals: list[dict], threshold: float = 0.8) -> dict:
    bad_labels = sum(r.get("metadata", r).get("split") != "train" for r in train) + \
        sum(t.get("split") != "eval" for t in evals)
    tr_ids = set(ID_RE.findall(" ".join(_all_text(r) for r in train)))
    ev_ids = set(ID_RE.findall(" ".join(_all_text(t) for t in evals)))
    tp = {_user(r) for r in train}
    ep = {_user(t) for t in evals}
    tg = [(p, _grams(p)) for p in tp]
    near = 0
    for p in ep:
        g = _grams(p)
        near += any(len(g & h) / len(g | h) >= threshold for q, h in tg if q != p)
    res = {
        "split_labels": bad_labels,
        "entity_overlap": len(tr_ids & ev_ids),
        "exact_prompts": len(tp & ep),
        "near_duplicates": near,
        "template_overlap": len({_mask(p) for p in ep} & {_mask(p) for p in tp}),
        "train_records": len(train), "eval_episodes": len(evals),
        "overlapping_ids_sample": sorted(tr_ids & ev_ids)[:10],
    }
    res["pass"] = not (res["split_labels"] or res["entity_overlap"] or res["exact_prompts"] or res["near_duplicates"])
    return res


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
