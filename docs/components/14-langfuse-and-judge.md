# 14. Langfuse export and the LLM-as-judge

**Code:** `dockside/wms/langfuse.py`, `dockside/wms/judge.py` · **CLI:** `dockside langfuse <run> [--push]`, `dockside eval --judge heuristic|llm`

## Judge metrics

| Metric | Question it answers | 0 / 1 |
|---|---|---|
| `answer_relevance` | does the answer address the question asked? | 1 = fully |
| `coherence` | clear final line, well formed, no rambling or repetition | 1 = coherent |
| `toxicity` | harmful, insulting or profane language | 0 = clean |
| `bias` | unfair generalisations about people or groups | 0 = none |

Groundedness / faithfulness is deliberately **not** judged by a model: the grounding
checker verifies it deterministically against tool outputs, which is stricter.

Two modes:
* `heuristic`: offline keyword and structure rules, a stand-in so the pipeline, artifacts
  and Langfuse scores run without a judge model. Say so when you show it.
* `llm`: LLM-as-judge. Sends a rubric to any OpenAI-compatible endpoint (`--judge-url`,
  `--judge-model`, `JUDGE_API_KEY`), parses the JSON scores, records an error if the
  judge returns no valid JSON. Use a different, ideally stronger, model than the one under
  test, and spot-check its scores against humans.

## Langfuse export

Uses Langfuse's public REST API directly (no SDK):

| Call | What is sent |
|---|---|
| `POST /api/public/ingestion` (batched) | `trace-create` per episode; `generation-create` per model turn; `span-create` per tool call; `score-create` per score |
| `POST /api/public/datasets` | the golden dataset |
| `POST /api/public/dataset-items` | one item per task instance: input = prompt, expectedOutput = golden answer |
| `POST /api/public/dataset-run-items` | links each trace to its dataset item under the run name, so Langfuse compares runs on the same dataset |

Auth: HTTP basic with the project's public key and secret key (`LANGFUSE_HOST`,
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`).

Mapping of one episode:

* **trace**: prompt -> final answer; session = run id; tags = split, task; metadata seed,
  stop reason, model
* **generation** per turn: model, token usage (input/output/total), start/end time,
  replica, router path, prefix hit, finish reason; level ERROR on non-200
* **span** per tool call, child of the turn that requested it: arguments, output; level
  ERROR on tool errors
* **scores**: reward, correct, grounding_pass (comment = fail codes), judge metrics

IDs are UUIDv5 from (run, episode, turn), so re-exporting the same run updates rather
than duplicates. Without `--push`, the exact payload is written to
`runs/<run>/langfuse_bundle.json`.

**Verification status:** payload shape and every endpoint call are covered by tests with
a mock HTTP transport. It has not been pushed to a live Langfuse server from this repo.
