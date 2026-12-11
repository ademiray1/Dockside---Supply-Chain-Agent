# 10. Verifiable rewards and the grounding checker

**Code:** `dockside/wms/rewards.py`, `dockside/wms/grounding.py`

## Reward

```
reward = 1 if (correct AND grounding passed) else 0
```

A right answer reached by guessing still scores 0: a guess that happens to match is not a
behaviour you want to promote or train on.

**Read tasks:** the last `ANSWER:` line is normalised (whitespace removed, upper case,
lists sorted) and must match one of the golden answers (ties accepted). They also must
not have written anything: a successful `move_allocation` during a read task fails
`no_unexpected_write`.

**Write task:** the prose is not trusted; the database is diffed before vs after:

| Check | Fails when |
|---|---|
| `target_filled` | the target line did not reach the expected allocation |
| `conserved` | total allocated per item changed (stock invented or destroyed) |
| `donors_store_only` | a line lost stock that is not a STORE line of the same item |
| `no_over_allocation` | any line above ordered or below zero |
| `other_items_intact` | another item's allocation changed |

This is the "verifiable reward" idea used in RL for tool-using agents (and in GRPO with
verifiable rewards): score the outcome in the environment, not the wording.

## Grounding checker

Every concrete claim in the answer must come from tool evidence. Rule based, so it is
deterministic, free and runs on every trajectory. Evidence = the user prompt + outputs and
arguments of tool calls that succeeded.

| Hard-fail gate | Triggers when |
|---|---|
| `no_tool_evidence` | the answer has concrete claims (new IDs or a number) but no tool call succeeded |
| `unsupported_id` | an ID (CUST/ITEM/WAVE/SL/SH/TRL-nnnn) in the answer is not in the evidence |
| `empty_data_fabrication` | every read tool returned zero records, yet the answer lists new IDs |
| `tool_error_fabrication` | the answer says stock was moved, but every `move_allocation` call failed |
| `ungrounded_ranking` | "most/highest/top/largest" without a summary call or a list of >= 2 records |
| `unsupported_number` | the ANSWER number is not a count, list length or value in any tool output |

In eval vocabulary this is a **faithfulness / groundedness** check (is the answer
supported by the retrieved context), done deterministically instead of by an LLM judge.
Softer qualities (relevance, coherence, toxicity, bias) are scored separately by the judge
and never overrule a hard fail.
