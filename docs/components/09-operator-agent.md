# 9. Operator agent and the simulator's tool-calling policy

**Code:** `dockside/wms/agent.py`, `dockside/wms/policy.py` · **CLI:** `dockside agent`

## The loop

```
messages = [system rules, user question]
for turn in 0..max_turns-1:
    reply = POST /v1/chat/completions {messages, tools, tool_choice: auto, temperature: 0}
    if reply.message.tool_calls:
        append the assistant message with its tool_calls
        for each call: parse JSON arguments -> env.call(name, args)
                       append {"role": "tool", "tool_call_id": id, "content": json(output)}
    else:
        answer = reply.message.content; stop = "final"; break
else: stop = "max_turns"
score = env.score(answer)
```

This is the plain OpenAI function-calling protocol, so the same agent runs against the
router + simulator, `vllm serve` with a tool-call parser enabled
(`--enable-auto-tool-choice --tool-call-parser <model-family>`), or a hosted API.
Invalid JSON arguments become a tool error the model sees, not a crash.

## What gets recorded (the trajectory)

Per episode: task, seed, split, prompt, final answer, stop reason, full message list, and
per turn: latency, HTTP status, prompt and completion tokens, finish reason, which replica
served it, the router path (retries), whether prefix affinity hit, and each tool call
with its error if any. The gym's score is attached at the end.

## Why agents are a serving problem

Every turn re-sends the whole conversation: system rules + question + all earlier tool
calls and results. Prompt tokens grow each turn (measured by `bench-agent` and shown per
turn in the UI). So an agent:

* costs the sum of its turns, not one request;
* benefits heavily from prefix caching (turn N+1 shares turn N's whole prompt);
* holds KV cache for its peak context for the whole episode.

## The scripted policy (simulator only)

The simulator cannot reason, so when a request carries `tools` it asks
`policy.py` what a model would do. The policy is stateless: it reads the conversation and
returns tool calls or a final answer in OpenAI's message shape.

* **expert**: recognises the task from the question, calls the right tools (two in
  parallel for `inbound_fixable`; list -> allocations -> one or more `move_allocation`
  calls for the rebalance), and answers only from tool outputs. Verified: solves all 6
  tasks on 8 seeds (48 episodes) with reward 1.
* **sloppy**: answers at once without tools and invents IDs, the way a weak or
  ungrounded model does. Verified: every task scores 0 and fails grounding.

Switch at runtime with `POST /debug/policy` on the router (the UI's model selector).
With real vLLM this file is not used; the model decides.
