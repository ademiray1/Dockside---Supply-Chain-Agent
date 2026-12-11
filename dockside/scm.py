"""Supply-chain copilot workload: the thing the inference stack is serving.

A warehouse planner asks an LLM questions about inventory. Every question carries the same
long prefix (planning policy + a snapshot of the distribution center's inventory), then a
short question. That shape is why inference serving matters here: the prefix is large and
shared (prefix caching / cache-aware routing pays off), the answers must be right (so we
score them against golden answers computed from the data), and the load is bursty
(planners ask all at once at shift start).

All data below is synthetic. Golden answers are computed from the data, never typed in.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import httpx

# sku, name, on_hand, daily_demand, lead_time_days, safety_stock, in_transit_qty, eta_days
SKUS = [
    ("SKU-101", "Bottled water 24pk", 4800, 400, 5, 800, 0, 0),
    ("SKU-102", "Paper towels 12ct", 1500, 150, 7, 300, 2000, 3),
    ("SKU-103", "Canned tomatoes 12ct", 600, 100, 10, 200, 1500, 9),
    ("SKU-104", "Frozen peas 10lb", 200, 40, 6, 80, 400, 4),
    ("SKU-105", "Laundry detergent 64oz", 3000, 100, 14, 500, 0, 0),
    ("SKU-106", "Rice 20lb", 900, 60, 12, 150, 600, 10),
    ("SKU-107", "Olive oil 1L", 320, 80, 8, 160, 800, 6),
    ("SKU-108", "Batteries AA 48ct", 2400, 30, 20, 100, 0, 0),
]

POLICY = (
    "You are a supply chain planning copilot for a regional distribution center (DC). "
    "Definitions: days_of_cover = on_hand / daily_demand. reorder_point = daily_demand * "
    "lead_time_days + safety_stock. A SKU stocks out when days_of_cover is less than the "
    "arrival day (eta_days) of its in-transit purchase order (PO). order_up_to uses a "
    "21-day cover target: qty = 21 * daily_demand + safety_stock - on_hand - in_transit_qty, "
    "never below 0. Reply with one line only: 'ANSWER: <value>'. Lists are comma-separated "
    "SKU ids sorted ascending."
)


def snapshot() -> str:
    head = "sku | name | on_hand | daily_demand | lead_time_days | safety_stock | in_transit_qty | eta_days"
    return "\n".join([head] + [" | ".join(str(x) for x in row) for row in SKUS])


def _by_id() -> dict[str, dict]:
    keys = ("sku", "name", "on_hand", "demand", "lead", "safety", "transit", "eta")
    return {r[0]: dict(zip(keys, r, strict=True)) for r in SKUS}


def cover(s: dict) -> float:
    return s["on_hand"] / s["demand"]


@dataclass(frozen=True)
class Scenario:
    id: str
    question: str
    golden: str

    def prompt(self) -> str:
        # The marker lets the simulator find the scenario; real vLLM just ignores it.
        return (f"{POLICY}\n\nInventory snapshot (today = day 0):\n{snapshot()}\n\n"
                f"[[scm:{self.id}]] Question: {self.question}")


def build_scenarios() -> list[Scenario]:
    d = _by_id()
    out = []

    first = min(d.values(), key=cover)
    out.append(Scenario("stockout_first", "Which SKU has the fewest days of cover?", first["sku"]))

    last = max(d.values(), key=cover)
    out.append(Scenario("overstock", "Which SKU has the most days of cover (overstock risk)?", last["sku"]))

    s = d["SKU-103"]
    rop = s["demand"] * s["lead"] + s["safety"]
    out.append(Scenario("reorder_point", "What is the reorder point for SKU-103?", str(rop)))

    s = d["SKU-107"]
    qty = max(0, 21 * s["demand"] + s["safety"] - s["on_hand"] - s["transit"])
    out.append(Scenario("order_up_to", "How many units of SKU-107 should we order to reach the 21-day target?", str(qty)))

    risky = sorted(x["sku"] for x in d.values() if x["transit"] and cover(x) < x["eta"])
    out.append(Scenario("will_stock_out", "Which SKUs with an in-transit PO will stock out before the PO arrives?", ",".join(risky)))

    s = d["SKU-104"]
    short = max(0, math.ceil(s["eta"] + 6 - cover(s)))
    out.append(Scenario("late_po_days_short", "The PO for SKU-104 slips by 6 days. How many days will SKU-104 be out of stock?", str(short)))
    return out


def extract_answer(text: str) -> str:
    m = re.search(r"ANSWER:\s*(.+)", text)
    return re.sub(r"\s+", "", m.group(1)).strip(".") if m else ""


def oracle_reply(prompt: str, mode: str = "right") -> str | None:
    """Simulator only: pretend to be a model that answers correctly (or wrongly)."""
    m = re.search(r"\[\[scm:(\w+)\]\]", prompt)
    if not m:
        return None
    sc = {s.id: s for s in build_scenarios()}.get(m.group(1))
    if not sc:
        return None
    return f"ANSWER: {'SKU-000' if mode == 'wrong' else sc.golden}"


@dataclass
class ScoredRun:
    scenario: str
    expected: str
    got: str
    ok: bool
    seconds: float
    replica: str
    prompt_tokens: int


async def run_scm(client: httpx.AsyncClient, model: str | None = None, repeat: int = 1,
                  max_tokens: int = 32) -> list[ScoredRun]:
    import asyncio
    import time

    if model is None:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]
    scenarios = build_scenarios() * repeat

    async def one(sc: Scenario) -> ScoredRun:
        t0 = time.perf_counter()
        r = await client.post("/v1/chat/completions", json={
            "model": model, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": sc.prompt()}]})
        dt = time.perf_counter() - t0
        if r.status_code != 200:
            return ScoredRun(sc.id, sc.golden, f"HTTP {r.status_code}", False, dt, "-", 0)
        body = r.json()
        got = extract_answer(body["choices"][0]["message"]["content"])
        return ScoredRun(sc.id, sc.golden, got, got == sc.golden, dt,
                         r.headers.get("x-dockside-replica", "-"), body["usage"]["prompt_tokens"])

    return list(await asyncio.gather(*(one(s) for s in scenarios)))
