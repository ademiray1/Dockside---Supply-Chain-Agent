# 8. Warehouse gym (synthetic WMS)

**Code:** `dockside/wms/data.py`, `tools.py`, `tasks.py`, `env.py`, `gym.py` · **Tests:** `tests/test_wms.py`

## What it is

A small, fully synthetic Warehouse Management System an AI operator agent can act on.
"Gym" in the reinforcement-learning sense: an environment you can reset, act in, and get a
score from. All data, IDs, tool names and prompts were written for this project; nothing
comes from a real WMS.

## The warehouse (`data.py`)

One seed -> one deterministic warehouse (same seed, same state, every time).

| Table | Columns | Meaning |
|---|---|---|
| `customers` | customer_id, name, channel | 3 STORE (retail stores) and 2 ECOM (e-commerce) customers |
| `items` | item_id, description, on_hand | 8 SKUs and their stock |
| `waves` | wave_id, released_hour | release batches of shipments |
| `shipment_lines` | line_id, shipment_id, wave_id, customer_id, item_id, qty_ordered, qty_allocated, due_hours | one item on one shipment. **Short** when allocated < ordered |
| `inbound` | trailer_id, item_id, qty, eta_hours | trucks on the way |

How shorts appear: stock per item is set to 55-100% of demand, then allocated line by line
in due-time order until it runs out, so later lines go short (about a third of lines, like
a busy shift).

**Split-aware ID ranges:** train episodes use IDs from 10000, eval from 50000, each seed
gets its own 40-ID block. An ID seen in training data can never appear in an eval
episode, which is what the contamination guard checks.

## Tools (`tools.py`)

OpenAI function-calling schemas plus implementations. Rules: pure function of (database,
arguments); bad input returns `{"error": ...}` instead of raising, so the model sees the
error and the grounding checker can catch answers built on a failed call.

| Tool | Kind | Returns |
|---|---|---|
| `list_short_lines(wave_id?, customer_id?, item_id?)` | read | short lines with qty_short and due time |
| `short_summary(group_by, metric)` | read | short lines and units grouped by customer, item or wave, worst first |
| `get_item_inventory(item_id)` | read | on hand, allocated, available |
| `list_inbound(item_id?)` | read | trailers with qty and ETA |
| `list_allocations(item_id, channel?)` | read | lines holding stock of an item |
| `move_allocation(from_line_id, to_line_id, qty)` | **write** | moves units between lines of the same item; refuses different items, more than the source holds, or over-allocating the target |

## Tasks (`tasks.py`)

Jobs-to-be-done with golden answers **computed by SQL from the starting database**:

| Task | Question | Golden |
|---|---|---|
| `count_shorts` | How many lines are short? | count |
| `top_customer_shorts` | Which customer has the most short lines? | customer ID (all tied IDs accepted) |
| `top_item_short_qty` | Which item is missing the most units? | item ID (ties accepted) |
| `wave_shorts` | List the short lines in wave W | sorted line IDs or NONE |
| `inbound_fixable` | Which shorts can wait for receiving? | lines where a trailer of the same item arrives before due (`eta < due`) with qty >= short |
| `rebalance_ecom` (write) | Fill e-commerce line L from store lines | end state: L allocated to `min(ordered, allocated + store stock of that item)` |

Each task has two phrasings: variant 0 is used for the train split, variant 1 for eval,
so an eval prompt is never a copy of a training prompt.

## Episodes (`env.py`) and the service (`gym.py`)

An `Episode` = private in-memory SQLite + task instance + snapshot of the starting state
+ a log of every tool call **recorded by the environment**. Scoring reads that log, so an
agent cannot claim a call it never made.

| Endpoint | Purpose |
|---|---|
| `POST /episodes {seed, split, task_id?}` | create; returns prompt, system rules, tool schemas |
| `POST /episodes/{id}/call {name, arguments}` | run a tool |
| `POST /episodes/{id}/score {answer}` | reward + checks + grounding |
| `DELETE /episodes/{id}` | release |
| `GET /tasks`, `GET /tools`, `GET /health` | catalog, schemas, slots used / capacity |
| `POST /demo/episode` | run the whole agent against `MODEL_URL` (used by the UI) |

`MAX_EPISODES` caps concurrent episodes per gym unit; beyond it the gym answers 429 and
the pool waits or uses another unit. `LocalEnv` (in-process) and `HttpEnv` (over HTTP)
expose the same interface, so tests and a laptop run use the exact code path a cluster
run uses.
