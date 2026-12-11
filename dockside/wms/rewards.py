"""Verifiable reward: is the answer right, and did the database end up in the right state?

reward = correctness x grounding gate
  correctness  read tasks: the ANSWER line matches a golden answer (ties accepted)
               write task: database end-state checks all pass
  grounding    hard fail from grounding.py forces reward to 0, even when the answer is
               right by luck: a guess that happens to match is still a guess

State checks for the write task (what a WMS would refuse to commit):
  target_filled        the target line reached the expected allocation
  conserved            total allocated per item is unchanged (stock was moved, not invented)
  donors_store_only    only STORE lines of the same item gave up stock
  no_over_allocation   no line allocated above ordered or below zero
  other_items_intact   no other item's allocation changed
Read tasks must not write: any successful move_allocation fails them (unexpected_write).
"""

from __future__ import annotations

import re
from collections import defaultdict

from . import grounding
from .tasks import Golden


def normalise(value: str) -> str:
    v = re.sub(r"\s+", "", value or "").upper().strip(".")
    if "," in v:
        v = ",".join(sorted(x for x in v.split(",") if x))
    return v


def _state_checks(golden: Golden, before: dict, after: dict) -> dict[str, bool]:
    st = golden.state
    b = {r["line_id"]: r for r in before["shipment_lines"]}
    a = {r["line_id"]: r for r in after["shipment_lines"]}
    chan = {c["customer_id"]: c["channel"] for c in before["customers"]}
    tot_b, tot_a = defaultdict(int), defaultdict(int)
    for r in b.values():
        tot_b[r["item_id"]] += r["qty_allocated"]
    for r in a.values():
        tot_a[r["item_id"]] += r["qty_allocated"]
    donors = [lid for lid in b if a[lid]["qty_allocated"] < b[lid]["qty_allocated"]]
    return {
        "target_filled": a[st["line_id"]]["qty_allocated"] == st["target_allocated"],
        "conserved": tot_a == tot_b,
        "donors_store_only": all(chan[b[d]["customer_id"]] == "STORE" and b[d]["item_id"] == st["item_id"]
                                 for d in donors),
        "no_over_allocation": all(0 <= r["qty_allocated"] <= r["qty_ordered"] for r in a.values()),
        "other_items_intact": all(a[lid]["qty_allocated"] == b[lid]["qty_allocated"]
                                  for lid in b if b[lid]["item_id"] != st["item_id"]),
    }


def score(golden: Golden, prompt: str, tool_events: list[dict], answer: str,
          before: dict, after: dict) -> dict:
    g = grounding.check(prompt, tool_events, answer)
    wrote = any(e["name"] == "move_allocation" and "error" not in e["output"] for e in tool_events)
    if golden.kind == "state":
        checks = _state_checks(golden, before, after)
        correct = all(checks.values())
    else:
        got = normalise(grounding.answer_value(answer))
        checks = {"answer_matches": got in {normalise(x) for x in golden.accept},
                  "no_unexpected_write": not wrote}
        correct = all(checks.values())
    return {"reward": 1.0 if correct and g["pass"] else 0.0, "correct": correct,
            "checks": checks, "grounding": g, "answer": grounding.answer_value(answer)}
