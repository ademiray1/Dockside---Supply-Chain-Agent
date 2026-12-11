"""Jobs-to-be-done for a warehouse operator, with golden answers computed from the database.

Every task has:
  * phrasings  - several ways a planner might ask. Variant 0 is used for the train split
                 and variant 1 for eval, so an eval prompt is never a copy of a train prompt
  * params()   - picks concrete IDs from this episode's warehouse (a wave, a short line)
  * golden()   - the correct answer, computed by SQL over the starting database. Never typed in.

Read tasks are scored on the final 'ANSWER:' line. The write task is scored on the
database end state, because a correct-sounding sentence is not proof stock moved.
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass, field

from .data import SHORT_SQL, rows

SYSTEM_PROMPT = (
    "You are a warehouse operations assistant for one distribution center. Use the tools to "
    "look up facts; never guess IDs or quantities. A shipment line is short when its allocated "
    "quantity is below its ordered quantity. A short line can be covered by an inbound trailer "
    "when a trailer for the same item arrives before the line is due (eta_hours < due_hours) and "
    "carries at least the short quantity. Only move allocation from STORE lines to ECOM lines, "
    "and never over-allocate a line. Finish with one line: 'ANSWER: <value>'. For lists, give "
    "comma-separated IDs sorted ascending; write NONE if the list is empty."
)


@dataclass(frozen=True)
class Golden:
    kind: str                      # int | id | ids | state
    accept: tuple = ()             # acceptable normalised answers (ties allowed)
    state: dict = field(default_factory=dict)   # for kind=state: what must hold at the end

    def to_dict(self) -> dict:
        return {"kind": self.kind, "accept": list(self.accept), "state": self.state}


def _top(groups: list[dict], col: str) -> tuple:
    if not groups:
        return ("NONE",)
    best = groups[0][col]
    return tuple(sorted(g["key"] for g in groups if g[col] == best))


def _ids(xs) -> tuple:
    xs = sorted(xs)
    return (",".join(xs) if xs else "NONE",)


def _summary(db, col: str) -> list[dict]:
    return rows(db, f"SELECT {col} AS key, COUNT(*) AS short_lines, SUM(qty_short) AS short_qty "
                    f"FROM ({SHORT_SQL}) GROUP BY {col}")


class Task:
    id: str = ""
    write = False
    phrasings: tuple[str, ...] = ()

    def params(self, db: sqlite3.Connection, rng: random.Random) -> dict:
        return {}

    def golden(self, db: sqlite3.Connection, p: dict) -> Golden:
        raise NotImplementedError

    def prompt(self, p: dict, variant: int) -> str:
        return self.phrasings[variant % len(self.phrasings)].format(**p)


class CountShorts(Task):
    id = "count_shorts"
    phrasings = ("How many shipment lines are short right now?",
                 "Give me the total number of active short lines in the building.")

    def golden(self, db, p):
        return Golden("int", (str(len(rows(db, SHORT_SQL))),))


class TopCustomer(Task):
    id = "top_customer_shorts"
    phrasings = ("Which customer has the most short lines?",
                 "Who is the customer hit by the highest count of shorts?")

    def golden(self, db, p):
        g = sorted(_summary(db, "customer_id"), key=lambda r: -r["short_lines"])
        return Golden("id", _top(g, "short_lines"))


class TopItemQty(Task):
    id = "top_item_short_qty"
    phrasings = ("Which item has the largest total short quantity?",
                 "What SKU are we missing the most units of across all orders?")

    def golden(self, db, p):
        g = sorted(_summary(db, "item_id"), key=lambda r: -r["short_qty"])
        return Golden("id", _top(g, "short_qty"))


class WaveShorts(Task):
    id = "wave_shorts"
    phrasings = ("List the short shipment lines in wave {wave_id}.",
                 "Which lines in {wave_id} did not get full allocation?")

    def params(self, db, rng):
        return {"wave_id": rng.choice([r["wave_id"] for r in rows(db, "SELECT wave_id FROM waves ORDER BY 1")])}

    def golden(self, db, p):
        return Golden("ids", _ids(r["line_id"] for r in rows(db, SHORT_SQL) if r["wave_id"] == p["wave_id"]))


class InboundFixable(Task):
    id = "inbound_fixable"
    phrasings = ("Which short lines can be covered by an inbound trailer before they are due?",
                 "Can any shorts be solved by waiting for receiving? List the lines.")

    def golden(self, db, p):
        trl = rows(db, "SELECT * FROM inbound")
        ok = [s["line_id"] for s in rows(db, SHORT_SQL)
              if any(t["item_id"] == s["item_id"] and t["eta_hours"] < s["due_hours"]
                     and t["qty"] >= s["qty_short"] for t in trl)]
        return Golden("ids", _ids(ok))


class RebalanceEcom(Task):
    id = "rebalance_ecom"
    write = True
    phrasings = ("E-commerce line {line_id} is short. Move allocation from store orders of the "
                 "same item to fill it.",
                 "Rebalance stock so web order line {line_id} ships complete, taking units from "
                 "store lines for that item.")

    def params(self, db, rng):
        shorts = rows(db, SHORT_SQL)
        store_stock = {r["item_id"]: r["q"] for r in rows(
            db, "SELECT l.item_id, SUM(l.qty_allocated) AS q FROM shipment_lines l "
                "JOIN customers c USING (customer_id) WHERE c.channel='STORE' GROUP BY l.item_id")}
        # Prefer what a planner would actually ask about: an e-commerce short that store
        # stock can cover. Fall back to any e-commerce short, then any short.
        for pool in ([r for r in shorts if r["channel"] == "ECOM" and store_stock.get(r["item_id"], 0) > 0],
                     [r for r in shorts if r["channel"] == "ECOM"], shorts):
            if pool:
                return {"line_id": rng.choice(pool)["line_id"]}
        raise ValueError("warehouse has no short lines")

    def golden(self, db, p):
        ln = rows(db, "SELECT * FROM shipment_lines WHERE line_id=?", (p["line_id"],))[0]
        donors = rows(db, "SELECT COALESCE(SUM(l.qty_allocated),0) AS q FROM shipment_lines l "
                          "JOIN customers c USING (customer_id) WHERE l.item_id=? AND c.channel='STORE' "
                          "AND l.line_id<>?", (ln["item_id"], ln["line_id"]))[0]["q"]
        target = min(ln["qty_ordered"], ln["qty_allocated"] + donors)
        return Golden("state", state={"line_id": ln["line_id"], "item_id": ln["item_id"],
                                      "target_allocated": target})


TASKS: dict[str, Task] = {t.id: t for t in (
    CountShorts(), TopCustomer(), TopItemQty(), WaveShorts(), InboundFixable(), RebalanceEcom())}
VARIANT = {"train": 0, "eval": 1}


@dataclass
class Instance:
    task_id: str
    seed: int
    split: str
    params: dict
    prompt: str
    golden: Golden


def instantiate(task_id: str, db: sqlite3.Connection, seed: int, split: str) -> Instance:
    t = TASKS[task_id]
    p = t.params(db, random.Random(f"{task_id}:{split}:{seed}"))
    return Instance(task_id, seed, split, p, t.prompt(p, VARIANT[split]), t.golden(db, p))
