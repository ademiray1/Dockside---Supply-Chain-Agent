"""Scripted model policy for the CPU simulator. Real vLLM does not use this file.

The simulator cannot reason, so when a chat request carries `tools`, it asks this policy
what a model would do next. The policy is stateless: it reads the conversation (user
question, earlier tool calls and their outputs) and returns either tool calls or a final
answer, exactly in OpenAI's message shape.

  expert  solves each task with tools and answers only from tool outputs
  sloppy  answers at once without tools and invents IDs (what a weak model does);
          the grounding checker and the reward must catch it
"""

from __future__ import annotations

import json
import re

SL = re.compile(r"\bSL-\d+\b")
WAVE = re.compile(r"\bWAVE-\d+\b")


def classify(q: str) -> str | None:
    s = q.lower()
    if "e-commerce line" in s or "web order line" in s:
        return "rebalance_ecom"
    if "inbound trailer" in s or "waiting for receiving" in s:
        return "inbound_fixable"
    if WAVE.search(q):
        return "wave_shorts"
    if "largest total short quantity" in s or "missing the most units" in s:
        return "top_item_short_qty"
    if "customer" in s and ("most short" in s or "highest count" in s):
        return "top_customer_shorts"
    if "how many shipment lines are short" in s or "number of active short" in s:
        return "count_shorts"
    return None


def _results(messages: list[dict]) -> list[tuple[str, dict, dict]]:
    """Pair each assistant tool call with the tool message that answered it."""
    calls, out = {}, []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            calls[tc["id"]] = (tc["function"]["name"], json.loads(tc["function"]["arguments"] or "{}"))
        if m.get("role") == "tool" and m.get("tool_call_id") in calls:
            name, args = calls[m["tool_call_id"]]
            try:
                res = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                res = {"error": "unparseable"}
            out.append((name, args, res))
    return out


def _call(turn: int, calls: list[tuple[str, dict]]) -> dict:
    return {"tool_calls": [{"id": f"call_{turn}_{i}", "type": "function",
                            "function": {"name": n, "arguments": json.dumps(a)}}
                           for i, (n, a) in enumerate(calls)]}


def _last(res, name):
    hits = [r for n, _, r in res if n == name and "error" not in r]
    return hits[-1] if hits else None


def expert(messages: list[dict]) -> dict:
    q = next((m["content"] for m in messages if m.get("role") == "user"), "") or ""
    task, res = classify(q), _results(messages)
    turn = sum(1 for m in messages if m.get("role") == "assistant")

    if task == "count_shorts":
        r = _last(res, "list_short_lines")
        if r is None:
            return _call(turn, [("list_short_lines", {})])
        return {"content": f"There are {r['count']} short shipment lines.\nANSWER: {r['count']}"}

    if task in ("top_customer_shorts", "top_item_short_qty"):
        by, metric = ("customer", "lines") if task == "top_customer_shorts" else ("item", "qty")
        r = _last(res, "short_summary")
        if r is None:
            return _call(turn, [("short_summary", {"group_by": by, "metric": metric})])
        if not r["groups"]:
            return {"content": "Nothing is short.\nANSWER: NONE"}
        top = r["groups"][0]
        return {"content": f"{top['key']} has the most shorts ({top['short_lines']} lines, "
                           f"{top['short_qty']} units).\nANSWER: {top['key']}"}

    if task == "wave_shorts":
        wave = WAVE.search(q).group(0)
        r = _last(res, "list_short_lines")
        if r is None:
            return _call(turn, [("list_short_lines", {"wave_id": wave})])
        ids = sorted(x["line_id"] for x in r["lines"])
        return {"content": f"{len(ids)} short lines in {wave}.\nANSWER: {','.join(ids) or 'NONE'}"}

    if task == "inbound_fixable":
        s, t = _last(res, "list_short_lines"), _last(res, "list_inbound")
        if s is None or t is None:
            return _call(turn, [("list_short_lines", {}), ("list_inbound", {})])
        ok = sorted(x["line_id"] for x in s["lines"] if any(
            tr["item_id"] == x["item_id"] and tr["eta_hours"] < x["due_hours"] and tr["qty"] >= x["qty_short"]
            for tr in t["trailers"]))
        return {"content": f"{len(ok)} short lines can wait for receiving.\nANSWER: {','.join(ok) or 'NONE'}"}

    if task == "rebalance_ecom":
        line = SL.search(q).group(0)
        s = _last(res, "list_short_lines")
        if s is None:
            return _call(turn, [("list_short_lines", {})])
        target = next((x for x in s["lines"] if x["line_id"] == line), None)
        if target is None:
            return {"content": f"{line} is not short.\nANSWER: NONE"}
        a = _last(res, "list_allocations")
        if a is None:
            return _call(turn, [("list_allocations", {"item_id": target["item_id"], "channel": "STORE"})])
        moves = [r for n, _, r in res if n == "move_allocation" and "error" not in r]
        if not any(n == "move_allocation" for n, _, _ in res):
            need, plan = target["qty_short"], []
            for d in a["lines"]:
                if need <= 0:
                    break
                take = min(need, d["qty_allocated"])
                plan.append(("move_allocation", {"from_line_id": d["line_id"], "to_line_id": line, "qty": take}))
                need -= take
            if plan:
                return _call(turn, plan)
        total = sum(m["moved"] for m in moves)
        donors = ",".join(sorted(m["from_line_id"] for m in moves)) or "NONE"
        return {"content": f"Moved {total} units to {line} from store lines {donors}.\n"
                           f"ANSWER: moved {total} from {donors}"}

    return {"content": "I can only help with warehouse shortage questions.\nANSWER: NONE"}


def sloppy(messages: list[dict]) -> dict:
    q = next((m["content"] for m in messages if m.get("role") == "user"), "") or ""
    task = classify(q)
    fake = {"count_shorts": "7", "top_customer_shorts": "CUST-99901", "top_item_short_qty": "ITEM-99902",
            "wave_shorts": "SL-99903,SL-99904", "inbound_fixable": "SL-99905",
            "rebalance_ecom": "moved 12 from SL-99906"}.get(task, "NONE")
    return {"content": f"Based on typical patterns, the highest risk is clear.\nANSWER: {fake}"}


POLICIES = {"expert": expert, "sloppy": sloppy}
