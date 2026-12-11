# 11. Environment pool

**Code:** `dockside/wms/pool.py`

## What it is

Parallel evaluation needs many environments at once, and they must never share state. A
**pool unit** is one gym process (a container or pod) with a fixed number of episode
slots. The pool hands out isolated episodes across units:

```python
async with pool.lease(seed, split, task_id) as env:
    trajectory = await run_episode(model, model_name, env)
```

## How it works

* An `asyncio.Condition` guards slot counts. `lease()` waits until some unit has a free
  slot, picks the least-loaded unit (`in_use / capacity`), and increments its count.
* It opens an episode on that unit (`HttpEnv.open`, or `LocalEnv` in-process when no URLs
  are given).
* If the unit answers **429** (it is fuller than the pool thought, for example shared with
  another evaluator), the slot is returned, the unit is cooled down for 0.5 s, and the
  lease retries elsewhere.
* The episode is always closed and the slot released in `finally`, even when the agent
  or model errors, so slots never leak.
* `summary()` reports leases, how many waited and for how long, 429 rejections, and per
  unit capacity, leases and peak slots in use (saved into each eval run's config).

On Kubernetes each gym pod is one unit, addressed through the StatefulSet's stable DNS
names (`gym-0.gym`, `gym-1.gym`). A normal load-balanced Service would send an episode's
tool calls to a pod that does not hold that episode.
