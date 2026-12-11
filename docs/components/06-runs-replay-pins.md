# 6. Reproducible runs, replay and image pinning

**Code:** `dockside/runs.py`, `dockside/pins.py` · **CLI:** `dockside run`, `dockside replay`, `dockside pins lint|pin`

## Pipeline

`dockside run configs/<name>.yaml` executes plan -> deploy -> validate -> bench ->
diagnose -> report and writes `runs/<id>/`:

| File | Content |
|---|---|
| `config.yaml` | the exact config that ran |
| `manifest.json` | config SHA-256 (12 chars), git commit, simulator image id, every deploy image reference, Python and key package versions, UTC time |
| `plan.json` | the topology plan |
| `sim.env` | engine timing / KV capacity derived from the plan |
| `results.json` | conformance, benchmark levels, diagnosis findings |
| `report.md` | human-readable summary |

`dockside replay <id>` re-runs the stored config and diffs the new results against the
original (pass/fail changes, benchmark deltas), which is how you show a regression or
prove a fix.

## Image pinning

A tag like `vllm/vllm-openai:latest` can point at different bits next week. Every image a
deployment pulls must be addressed by digest (`image@sha256:...`).

* `dockside pins lint` scans Dockerfiles, Compose files and `deploy/**` for image
  references without a digest and fails CI if it finds one (locally built `dockside-sim`
  images are exempt).
* `dockside pins pin` resolves tags to digests with `docker buildx imagetools` and
  rewrites the files.

Base image `python:3.12-slim` and `vllm/vllm-openai:v0.11.0` are pinned by digest.
