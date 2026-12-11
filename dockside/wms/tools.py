"""The tool surface an operator agent can call, in OpenAI function-calling format.

Design rules (the same ones that make tool-using agents testable in production):
  * every tool is a pure function of (database, arguments) -> JSON-serialisable dict
  * bad arguments return {"error": ...} instead of raising, so the model sees the error
    and the grounding checker can catch answers built on a failed call
  * read tools never change state; the single write tool validates every invariant
    before it touches the database
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

from .data import SHORT_SQL, rows


def _schema(name: str, desc: str, props: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required or []}}}


S = {"type": "string"}

TOOL_SCHEMAS = [
    _schema("list_short_lines",
            "List shipment lines that are short (allocated quantity below ordered quantity). "
            "Optional filters narrow the result.",
            {"wave_id": S, "customer_id": S, "item_id": S}),
    _schema("short_summary",
            "Count short lines and short quantity grouped by customer, item or wave, "
            "sorted from worst to best.",
            {"group_by": {"type": "string", "enum": ["customer", "item", "wave"]},
             "metric": {"type": "string", "enum": ["lines", "qty"],
                        "description": "sort by number of short lines or by short quantity"}},
            ["group_by"]),
    _schema("get_item_inventory", "On-hand, allocated and available quantity for one item.",
            {"item_id": S}, ["item_id"]),
    _schema("list_inbound", "Inbound trailers with item, quantity and hours until arrival.",
            {"item_id": S}),
    _schema("list_allocations",
            "Shipment lines that currently hold allocated stock of an item, optionally for "
            "one channel (STORE or ECOM).",
            {"item_id": S, "channel": {"type": "string", "enum": ["STORE", "ECOM"]}}, ["item_id"]),
    _schema("move_allocation",
            "WRITE. Move allocated units of the same item from one shipment line to another. "
            "Fails if the lines hold different items, the source lacks the units, or the "
            "target would be over-allocated.",
            {"from_line_id": S, "to_line_id": S, "qty": {"type": "integer"}},
            ["from_line_id", "to_line_id", "qty"]),
]
WRITE_TOOLS = {"move_allocation"}


def list_short_lines(db, wave_id=None, customer_id=None, item_id=None):
    sql, args = SHORT_SQL, []
    for col, val in (("l.wave_id", wave_id), ("l.customer_id", customer_id), ("l.item_id", item_id)):
        if val:
            sql += f" AND {col} = ?"
            args.append(val)
    out = rows(db, sql + " ORDER BY l.due_hours, l.line_id", tuple(args))
    return {"count": len(out), "lines": out}


def short_summary(db, group_by="customer", metric="lines"):
    col = {"customer": "customer_id", "item": "item_id", "wave": "wave_id"}.get(group_by)
    if col is None:
        return {"error": f"group_by must be customer, item or wave, not {group_by!r}"}
    order = "short_qty DESC, short_lines DESC" if metric == "qty" else "short_lines DESC, short_qty DESC"
    out = rows(db, f"SELECT {col} AS key, COUNT(*) AS short_lines, SUM(qty_short) AS short_qty "
                   f"FROM ({SHORT_SQL}) "
                   f"GROUP BY {col} ORDER BY {order}, key")
    return {"group_by": group_by, "metric": metric, "groups": out}


def get_item_inventory(db, item_id):
    it = rows(db, "SELECT item_id, description, on_hand FROM items WHERE item_id = ?", (item_id,))
    if not it:
        return {"error": f"unknown item {item_id!r}"}
    alloc = db.execute("SELECT COALESCE(SUM(qty_allocated),0) FROM shipment_lines WHERE item_id=?",
                       (item_id,)).fetchone()[0]
    return {**it[0], "allocated": alloc, "available": it[0]["on_hand"] - alloc}


def list_inbound(db, item_id=None):
    sql = "SELECT * FROM inbound" + (" WHERE item_id = ?" if item_id else "") + " ORDER BY eta_hours"
    out = rows(db, sql, (item_id,) if item_id else ())
    return {"count": len(out), "trailers": out}


def list_allocations(db, item_id, channel=None):
    sql = ("SELECT l.line_id, l.customer_id, c.channel, l.qty_ordered, l.qty_allocated, l.due_hours "
           "FROM shipment_lines l JOIN customers c USING (customer_id) "
           "WHERE l.item_id = ? AND l.qty_allocated > 0")
    args: list = [item_id]
    if channel:
        sql += " AND c.channel = ?"
        args.append(channel)
    out = rows(db, sql + " ORDER BY l.qty_allocated DESC, l.line_id", tuple(args))
    return {"item_id": item_id, "count": len(out), "lines": out}


def move_allocation(db, from_line_id, to_line_id, qty):
    try:
        qty = int(qty)
    except (TypeError, ValueError):
        return {"error": "qty must be an integer"}
    src = rows(db, "SELECT * FROM shipment_lines WHERE line_id = ?", (from_line_id,))
    dst = rows(db, "SELECT * FROM shipment_lines WHERE line_id = ?", (to_line_id,))
    if not src or not dst:
        return {"error": "unknown shipment line"}
    src, dst = src[0], dst[0]
    if from_line_id == to_line_id:
        return {"error": "source and target are the same line"}
    if src["item_id"] != dst["item_id"]:
        return {"error": "lines hold different items"}
    if qty <= 0 or qty > src["qty_allocated"]:
        return {"error": f"source line has {src['qty_allocated']} allocated, cannot move {qty}"}
    if dst["qty_allocated"] + qty > dst["qty_ordered"]:
        return {"error": f"target line would be over-allocated (needs {dst['qty_ordered'] - dst['qty_allocated']})"}
    db.execute("UPDATE shipment_lines SET qty_allocated = qty_allocated - ? WHERE line_id = ?", (qty, from_line_id))
    db.execute("UPDATE shipment_lines SET qty_allocated = qty_allocated + ? WHERE line_id = ?", (qty, to_line_id))
    db.commit()
    return {"moved": qty, "from_line_id": from_line_id, "to_line_id": to_line_id,
            "from_allocated": src["qty_allocated"] - qty, "to_allocated": dst["qty_allocated"] + qty}


TOOLS: dict[str, Callable] = {f.__name__: f for f in (
    list_short_lines, short_summary, get_item_inventory, list_inbound, list_allocations, move_allocation)}


def call(db: sqlite3.Connection, name: str, arguments: dict) -> dict:
    """Run one tool. Unknown tools and bad arguments come back as errors, never exceptions."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name!r}"}
    try:
        return fn(db, **(arguments or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
