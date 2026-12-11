# Day0 lab: from reference design to a validated multinode endpoint (60 min)

Audience: developers and evaluators who know Docker and some Kubernetes, not distributed
inference. Everyone runs on a laptop; the instructor repeats steps 5-6 on a GPU cluster.

## 0. Setup (5 min)

```bash
git clone <repo> && cd dockside
uv sync && uv run pytest -q
```

Checkpoint: `99 passed`.

## 1. Read a reference design as numbers (10 min)

```bash
uv run dockside plan --model llama-3.1-70b --gpu h100-80g --nodes 1 --gpus-per-node 8 --tp 1
uv run dockside plan --model llama-3.1-70b --gpu h100-80g --nodes 2 --gpus-per-node 8
```

Questions for the room: why does TP=1 fail? Why does the recommendation keep TP inside a
node? What does "full-ctx seqs" mean for `--max-num-seqs`?

## 2. Try a layout that spans nodes (5 min)

```bash
uv run dockside plan --model llama-3.1-405b --gpu h100-80g --nodes 2 --gpus-per-node 8 --tp 16
uv run dockside plan --model llama-3.1-405b --gpu h100-80g --nodes 2 --gpus-per-node 8 --tp 8 --pp 2
```

Compare the TP all-reduce cost. Same GPUs, different fabric traffic.

## 3. Deploy, validate, benchmark (15 min)

```bash
uv run dockside run configs/llama8b-h100-sim.yaml --keep-up
curl localhost:8080/debug/replicas
```

Open `runs/<id>/report.md`. Find: the launch command, which replica served which
requests, TTFT vs concurrency. Then `docker compose -p dockside down`.

## 4. Break it on purpose (15 min)

```bash
uv run dockside run configs/fault-collective-timeout.yaml
uv run dockside run configs/fault-kv-oom.yaml
```

Read the Diagnosis section. Why did conformance still pass? Which log line would you look
for first on a real cluster? What would you change before raising the NCCL timeout?

## 5. Reproduce someone else's result (5 min)

```bash
uv run dockside replay <run-id-from-your-neighbour>
```

Diffs within a few percent mean the setup is reproducible; larger ones tell you what drifted
(check `manifest.json`: config hash, image digests, versions).

## 6. Same checks, real hardware (instructor demo, 5 min)

```bash
kubectl apply -k deploy/k8s/overlays/gpu-vllm
uv run dockside run configs/real-vllm.yaml --url http://<lws-service>:8000
```

## Feedback

File what blocked you as an issue with the step number and the `runs/<id>/` folder
attached. Every lab ends with the top three fixes merged into this repo or the docs.

## Supply chain workload (added)

`uv run dockside scm --show` prints the prompt a planner's question becomes (policy + inventory
table + question). `uv run dockside scm` asks 6 questions and scores them against golden answers
computed from the data in `dockside/scm.py`. Set `SCM_ORACLE=wrong` on the engines to watch the
score drop to 0/6. See the README for what is real and what is simulated.

## Part 2: the warehouse agent (45 min)

### 8. One episode, every turn (10 min)

```bash
docker compose up -d --build
uv run dockside agent --gym http://localhost:8090 --task rebalance_ecom --seed 0
```

Read the output top to bottom: which tools were called, why prompt tokens grow each
turn, and which state checks decided the reward. Then open
`docs/components/10-rewards-and-grounding.md` and find the gate each check maps to.

### 9. Catch a guessing model (10 min)

```bash
uv run dockside eval --gym http://localhost:8090 --seeds 0-9 --run-id good
curl -X POST localhost:8080/debug/policy -H "content-type: application/json" -d '{"policy":"sloppy"}'
uv run dockside eval --gym http://localhost:8090 --seeds 0-9 --run-id sloppy --baseline runs/good
curl -X POST localhost:8080/debug/policy -H "content-type: application/json" -d '{"policy":"expert"}'
```

Checkpoint: `good` is PROMOTE, `sloppy` is DISCARD with grounding fails
`no_tool_evidence` and `unsupported_id` and a regression on every task.

### 10. Training data without leakage (10 min)

```bash
uv run dockside eval --gym http://localhost:8090 --split train --seeds 0-19 --run-id datagen
uv run dockside sft-export runs/datagen --out runs/sft
uv run dockside contamination --train runs/sft/train.jsonl --eval runs/good
```

Then add one eval episode to the training file by hand and rerun `contamination`: it
must fail on `entity_overlap` and `exact_prompts`.

### 11. Trace it and size it (15 min)

```bash
uv run dockside langfuse runs/good            # writes runs/good/langfuse_bundle.json
uv run dockside bench-agent --gym http://localhost:8090 --levels 1 4 16 --episodes 24
```

With a Langfuse project, set `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`
and add `--push`. Discuss: what does `peak ctx` x concurrency mean for the KV cache, and
how many generation GPUs would a 64 x 8 GRPO step need at this episodes/s?
