"""Grounding checker: every concrete claim in the answer must come from tool evidence.

Rule based, so it is fast, deterministic and cheap enough to run on every trajectory.
An LLM judge (see judge.py) can add softer scores, but cannot overrule a hard fail.

Hard-fail gates (any one -> pass=False, score=0):
  no_tool_evidence        concrete claims, but no tool call succeeded
  unsupported_id          an ID in the answer appears in no successful tool output, argument
                          or the user prompt
  empty_data_fabrication  every read tool returned zero records, yet the answer lists IDs
  tool_error_fabrication  the answer reports a move, but every move_allocation call failed
  ungrounded_ranking      'most/highest/top/largest' claimed without a summary or a list of
                          at least two records to rank
  unsupported_number      the ANSWER number is not a count, length or value seen in outputs
"""

from __future__ import annotations

import json
import re

ID_RE = re.compile(r"\b(?:CUST|ITEM|WAVE|SL|SH|TRL)-\d+\b")
RANK_RE = re.compile(r"\b(most|highest|top|largest|worst|biggest)\b", re.I)
MOVE_RE = re.compile(r"\b(moved|rebalanced|transferred|reallocated)\b", re.I)


def answer_value(text: str) -> str:
    m = re.findall(r"ANSWER:\s*(.+)", text or "")
    return m[-1].strip() if m else ""


def _numbers(obj, out: set[int]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        out.add(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, list):
        out.add(len(obj))
        for v in obj:
            _numbers(v, out)


def _records(obj) -> int:
    """Largest list length in a tool output: how many records it returned."""
    if isinstance(obj, list):
        return max([len(obj)] + [_records(v) for v in obj])
    if isinstance(obj, dict):
        return max([0] + [_records(v) for v in obj.values()])
    return 0


def check(prompt: str, tool_events: list[dict], answer: str) -> dict:
    ok = [e for e in tool_events if "error" not in e["output"]]
    failed = [e for e in tool_events if "error" in e["output"]]
    evidence = prompt + " " + " ".join(json.dumps(e["output"]) + json.dumps(e["arguments"]) for e in ok)
    seen_ids = set(ID_RE.findall(evidence))
    claimed = sorted(set(ID_RE.findall(answer or "")))
    new_ids = [i for i in claimed if i not in set(ID_RE.findall(prompt))]
    value = answer_value(answer)
    fails: list[str] = []

    concrete = bool(new_ids) or value.isdigit()
    if concrete and not ok:
        fails.append("no_tool_evidence")
    unsupported = [i for i in claimed if i not in seen_ids]
    if unsupported:
        fails.append("unsupported_id")
    reads = [e for e in ok if e["name"] != "move_allocation"]
    if reads and new_ids and all(_records(e["output"]) == 0 for e in reads):
        fails.append("empty_data_fabrication")
    moves = [e for e in tool_events if e["name"] == "move_allocation"]
    if MOVE_RE.search(answer or "") and moves and not any("error" not in e["output"] for e in moves):
        fails.append("tool_error_fabrication")
    if RANK_RE.search(answer or "") and ok and not (
            any(e["name"] == "short_summary" for e in ok) or any(_records(e["output"]) >= 2 for e in ok)):
        fails.append("ungrounded_ranking")
    if value.isdigit() and ok:
        nums: set[int] = set()
        for e in ok:
            _numbers(e["output"], nums)
        if int(value) not in nums:
            fails.append("unsupported_number")

    return {"pass": not fails, "score": 0.0 if fails else 1.0, "fails": fails,
            "claimed_ids": claimed, "unsupported_ids": unsupported,
            "tool_calls": len(tool_events), "tool_errors": len(failed)}
