"""Deterministic synthetic warehouse.

One seed -> one warehouse state, always the same. Train and eval splits draw IDs from
disjoint ranges, so an entity ID seen in training data can never appear in an eval
episode (see contamination.py).

Model (one distribution center):
  customers        STORE (retail stores) or ECOM (e-commerce) channel
  items            SKUs with on-hand stock
  waves            release batches of shipments
  shipment_lines   one item on one customer's shipment: ordered vs allocated quantity.
                   A line is SHORT when allocated < ordered.
  inbound          trailers on the way: item, quantity, hours until arrival (eta)
"""

from __future__ import annotations

import random
import sqlite3

SPLIT_BASE = {"train": 10_000, "eval": 50_000}

SCHEMA = """
CREATE TABLE customers (customer_id TEXT PRIMARY KEY, name TEXT, channel TEXT);
CREATE TABLE items (item_id TEXT PRIMARY KEY, description TEXT, on_hand INTEGER);
CREATE TABLE waves (wave_id TEXT PRIMARY KEY, released_hour INTEGER);
CREATE TABLE shipment_lines (
  line_id TEXT PRIMARY KEY, shipment_id TEXT, wave_id TEXT, customer_id TEXT,
  item_id TEXT, qty_ordered INTEGER, qty_allocated INTEGER, due_hours INTEGER);
CREATE TABLE inbound (trailer_id TEXT PRIMARY KEY, item_id TEXT, qty INTEGER, eta_hours INTEGER);
"""

STORE_NAMES = ["Northgate Market", "Riverside Grocer", "Hilltop Foods", "Lakeview Mart", "Cedar Corner"]
ECOM_NAMES = ["Web Orders East", "Web Orders West", "Marketplace Fulfilment"]
ITEMS = ["Sparkling water 12pk", "Oat cereal 500g", "Dish soap 750ml", "AA batteries 8ct",
         "Paper towels 6ct", "Coffee beans 1kg", "Olive oil 1L", "Rice 5kg", "Pasta 1kg",
         "Tomato sauce 680g", "Laundry pods 42ct", "Trash bags 50ct", "Granola bars 12ct",
         "Peanut butter 1kg"]


def build(seed: int, split: str = "eval") -> sqlite3.Connection:
    """Create an in-memory warehouse database for (seed, split)."""
    rng = random.Random(f"{split}:{seed}")
    base = SPLIT_BASE[split] + (seed % 1000) * 40
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)

    n_store, n_ecom = 3, 2
    custs = [(f"CUST-{base + i}", rng.choice(STORE_NAMES), "STORE") for i in range(n_store)]
    custs += [(f"CUST-{base + n_store + i}", rng.choice(ECOM_NAMES), "ECOM") for i in range(n_ecom)]
    db.executemany("INSERT INTO customers VALUES (?,?,?)", custs)

    items = [(f"ITEM-{base + i}", d, 0) for i, d in enumerate(rng.sample(ITEMS, 8))]
    waves = [(f"WAVE-{base + i}", 2 * i) for i in range(3)]
    db.executemany("INSERT INTO waves VALUES (?,?)", waves)

    lines, n = [], 0
    for s in range(12):
        cust = rng.choice(custs)
        wave = rng.choice(waves)[0]
        due = rng.randint(4, 30)
        for item in rng.sample(items, rng.randint(1, 3)):
            ordered = rng.choice([6, 12, 24, 36, 48])
            lines.append([f"SL-{base + n}", f"SH-{base + s}", wave, cust[0], item[0], ordered, ordered, due])
            n += 1

    # Allocate stock line by line; when stock runs out a line goes short. Stock is set so
    # roughly a third of lines are short, which is what a busy shift looks like.
    stock = {}
    for it in items:
        demand = sum(ln[5] for ln in lines if ln[4] == it[0])
        stock[it[0]] = int(demand * rng.uniform(0.55, 1.0))
    remaining = dict(stock)
    for ln in sorted(lines, key=lambda x: (x[7], x[0])):   # earliest due first
        give = min(ln[5], remaining[ln[4]])
        ln[6] = give
        remaining[ln[4]] -= give
    db.executemany("INSERT INTO items VALUES (?,?,?)", [(i, d, stock[i]) for i, d, _ in items])
    db.executemany("INSERT INTO shipment_lines VALUES (?,?,?,?,?,?,?,?)", lines)

    inbound = []
    for t, it in enumerate(rng.sample(items, 4)):
        inbound.append((f"TRL-{base + t}", it[0], rng.choice([12, 24, 48, 96]), rng.randint(2, 36)))
    db.executemany("INSERT INTO inbound VALUES (?,?,?,?)", inbound)
    db.commit()
    return db


def rows(db: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict]:
    return [dict(r) for r in db.execute(sql, args).fetchall()]


SHORT_SQL = """
SELECT l.line_id, l.shipment_id, l.wave_id, l.customer_id, c.channel, l.item_id,
       l.qty_ordered, l.qty_allocated, l.qty_ordered - l.qty_allocated AS qty_short, l.due_hours
FROM shipment_lines l JOIN customers c USING (customer_id)
WHERE l.qty_allocated < l.qty_ordered
"""


def snapshot(db: sqlite3.Connection) -> dict:
    """Plain-data copy of every table, used to diff state before and after an episode."""
    return {t: rows(db, f"SELECT * FROM {t} ORDER BY 1")
            for t in ("customers", "items", "waves", "shipment_lines", "inbound")}
