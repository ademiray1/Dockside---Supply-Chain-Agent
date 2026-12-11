# 13. Training data: SFT export and the contamination guard

**Code:** `dockside/wms/sft.py`, `dockside/wms/contamination.py` · **CLI:** `dockside sft-export`, `dockside contamination`

## SFT export

Turns trajectories worth imitating into supervised fine-tuning data for tool calling.

Kept only if: split is **train** (eval episodes are refused outright), stopped on a final
answer, grounding passed, reward 1. Duplicate (task, seed) pairs are dropped. Output is
OpenAI chat fine-tuning JSONL:

```json
{"messages": [system, user, assistant{tool_calls}, tool, ..., assistant{final}],
 "tools": [...tool schemas...], "metadata": {"task_id": ..., "seed": ..., "split": "train"}}
```

Tool calls and results stay in order, so the model learns when to call which tool and
how to answer from results. A deterministic hash of (task, seed) sends ~10% to `val.jsonl`.
Counts per keep/drop reason are reported.

Typical flow: run `dockside eval --split train` with a strong model or policy (data
generation), export, fine-tune (LoRA/SFT, outside this repo), then evaluate the new model
on the **eval** split and gate it against the baseline.

## Contamination guard

If eval examples or near copies are in the training data, eval scores measure memory, not
skill. Checks (all must be zero to pass):

| Check | How |
|---|---|
| `split_labels` | every training record says train, every eval episode says eval |
| `entity_overlap` | set intersection of IDs found anywhere in training text vs eval text |
| `exact_prompts` | identical user prompts across the sets |
| `near_duplicates` | word 3-gram Jaccard similarity >= 0.8 between any eval and train prompt |

Reported (not gated): `template_overlap`, eval phrasings that also appear in training once
IDs and numbers are masked. Train and eval use different phrasings, so it should be 0; a
non-zero value means eval tests recall of wording rather than generalisation.

The test suite proves both sides: clean data passes, and slipping one eval episode into
the training set fails on entity overlap and exact prompt.
