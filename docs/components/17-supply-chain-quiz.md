# 17. Supply-chain quiz workload (the first, simple workload)

**Code:** `dockside/scm.py` · **CLI:** `dockside scm [--show] [--repeat N]`

Before the agent existed, the stack served a single-turn workload: six inventory planning
questions over a synthetic distribution-center table (8 SKUs: on hand, daily demand, lead
time, safety stock, in-transit PO and ETA). Every prompt is the same ~300-token preamble
(planning rules + inventory table) plus one short question, which is why prefix affinity
sends them to the same replica.

Golden answers are computed from the table: fewest days of cover, most days of cover,
reorder point (`demand x lead time + safety stock`), order-up-to quantity for a 21-day
target, SKUs that stock out before their PO arrives, days out of stock if a PO slips.
The reply's `ANSWER:` line is compared to the golden value.

With the simulator, `SCM_ORACLE=right|wrong` makes the engine answer correctly or wrongly
so the pipeline can be shown passing (6/6) and failing (0/6). It shows the evaluation
pipeline works; it says nothing about a model's accuracy until a real model replaces the
oracle. The warehouse agent (components 8-15) is the richer, multi-turn version of the
same idea.
