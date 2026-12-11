"""A small synthetic Warehouse Management System (WMS) that an AI operator agent can act on.

Layers (each file owns one job):
  data.py    deterministic warehouse generator (seeded, split-aware ID ranges) -> SQLite
  tools.py   the tool surface the agent may call (OpenAI function schema + implementations)
  tasks.py   jobs-to-be-done: prompt templates + golden answers computed from the database
  rewards.py verifiable reward: answer vs golden, database end-state checks for writes
  grounding.py  hard-fail gates: claims in the answer must come from tool outputs
  policy.py  scripted model policy used by the CPU simulator (real vLLM does not need it)
  agent.py   the operator agent loop: model <-> tools until a final answer
  gym.py     HTTP service: episodes, tool calls, scoring
  pool.py    leases isolated episodes across gym units for parallel evaluation
"""
