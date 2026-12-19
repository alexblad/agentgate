# AgentGate

A lightweight, production-oriented Python runtime and evaluation harness for tool-calling LLM agents.

AgentGate puts a deterministic policy layer between the model and your tools:

- **Permission-scoped tool execution.** Sessions carry an access tier (`disabled`, `read_only`, `read_write`). Tools declare a capability (`read`, `write`, `restricted`). Restricted tools are hard-blocked unless explicitly allowlisted, and the policy gate enforces this even if the model is talked into requesting the tool.
- **Session lifecycle.** Revoking a session (logout or expiry) immediately blocks further model turns and tool calls.
- **Boundary hygiene.** A deterministic PII scrubber redacts emails, phone numbers, SSNs, payment-card numbers, and bearer/API tokens from inputs, tool outputs, stored history, and audit traces. Tool exceptions become structured `ToolError(code, safe_message, retryable)` values, so raw tracebacks never reach model context.
- **Context and token compaction.** Tool schemas the session isn't allowed to use (and tools irrelevant to the turn) are pruned before the model call; oversized tool payloads are truncated and long histories are compacted to a token budget. Every turn records `baseline_tokens` vs `compacted_tokens`.
- **CI-ready evals.** A golden suite of 26 cases checks policy enforcement, injection resistance, PII scrubbing, error recovery, session revocation, and token savings, and fails CI when thresholds are missed.

It runs fully offline with a deterministic mock model adapter (used by tests, CI, `agentgate demo`, and `agentgate eval`), and includes native stdlib adapters for both OpenAI-compatible and Azure OpenAI chat-completions endpoints for live use.

## Architecture

```mermaid
flowchart LR
    U[User turn] --> S{Session active<br/>and tier enabled?}
    S -- no --> R[Structured refusal]
    S -- yes --> P[PII scrub input]
    P --> O{In scope?}
    O -- no --> R
    O -- yes --> C[Context compaction:<br/>prune schemas, trim history]
    C --> M[Model adapter<br/>mock or OpenAI-compatible]
    M -- tool calls --> G{Policy gate:<br/>tier + restricted + revoked}
    G -- allowed --> T[safe_execute_tool<br/>structured errors]
    G -- blocked --> E[Structured ToolError]
    T --> H[PII scrub output]
    E --> M
    H --> M
    M -- final answer --> A[Scrubbed response + TurnTrace]
```

Turn pipeline: session check → PII scrub → out-of-scope check → context compaction → model call → policy-gated tool execution → structured error handling → trace recording (latency, tokens, policy decisions).

## Quickstart

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/alexblad/agentgate
cd agentgate
uv sync

uv run pytest -v
uv run agentgate demo
uv run agentgate eval --strict
```

### CLI

| Command | Description |
| --- | --- |
| `uv run agentgate demo` | Scripted showcase: allowed read, blocked write, injection attempt, PII scrubbing, session revocation, token savings. |
| `uv run agentgate eval [--strict] [--cases PATH] [--report-dir DIR] [--json]` | Runs `evals/cases.json`, prints pass rates and the benchmark table, optionally writes `eval_report.json` and `eval_report.md`. `--strict` exits non-zero if any case fails or a threshold is missed. |

### Live model (OpenAI-compatible)

```python
from agentgate.adapters import OpenAICompatibleAdapter
from agentgate.models import AccessTier, Session
from agentgate.runtime import AgentRuntime

adapter = OpenAICompatibleAdapter.from_env()  # reads the env vars below
runtime = AgentRuntime(adapter=adapter)
session = Session(session_id="user-123", access_tier=AccessTier.READ_ONLY)
print(runtime.run_turn(session, "Show me my account summary").response)
```

| Variable | Required | Default |
| --- | --- | --- |
| `AGENTGATE_API_KEY` | yes | – |
| `AGENTGATE_MODEL` | yes | – |
| `AGENTGATE_BASE_URL` | no | `https://api.openai.com/v1` |

The adapter uses the standard library (`urllib`) and sends `Authorization: Bearer <key>` to `{AGENTGATE_BASE_URL}/chat/completions`, so it works with OpenAI, local vLLM servers, and other OpenAI-compatible gateways. Endpoint errors are surfaced as a generic "temporarily unavailable" response.

### Live model (Azure OpenAI)

```python
from agentgate.adapters import AzureOpenAIAdapter
from agentgate.models import AccessTier, Session
from agentgate.runtime import AgentRuntime

adapter = AzureOpenAIAdapter.from_env()
runtime = AgentRuntime(adapter=adapter)
session = Session(session_id="user-123", access_tier=AccessTier.READ_ONLY)
print(runtime.run_turn(session, "Show me my account summary").response)
```

| Variable | Required | Default |
| --- | --- | --- |
| `AGENTGATE_API_KEY` | yes | – |
| `AGENTGATE_AZURE_ENDPOINT` | yes | – |
| `AGENTGATE_AZURE_DEPLOYMENT` | yes | – |
| `AGENTGATE_AZURE_API_VERSION` | no | `2024-10-21` |

`AzureOpenAIAdapter` sends the `api-key` header to `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}` without adding an `Authorization` header.

### Scoped write-tool argument passthrough

By default, all tool arguments are scrubbed before tool execution. When an authorized `WRITE` tool needs the real user-provided value (for example, `update_notification_email`), opt in per tool with `RegisteredTool(..., passthrough_raw_write_args=True)`. AgentGate resolves the turn's ephemeral in-memory placeholders only for that authorized write-tool invocation while keeping conversation history, tool outputs, responses, and audit traces strictly PII-scrubbed. Passthrough can also be disabled globally via `AgentRuntime(..., passthrough_raw_write_args=False)`.

## Benchmarks

Measured with `uv run agentgate eval --strict` using the deterministic mock adapter (offline). Token counts use a deterministic estimator (see `estimate_tokens` in `context.py`), so they are exactly reproducible; they approximate, but are not identical to, a model-specific tokenizer.

Results from the v1.1 verification run on 2026-12-19 (101/101 unit/integration tests passed; eval gate: 26/26 cases passed, pass rate 100%):

| Metric | Value |
| --- | ---: |
| Baseline tokens | 35,738 |
| Compacted tokens | 14,879 |
| Tokens saved | 20,859 |
| Token reduction | 58.37% |
| Benchmark model turns | 15 |
| Turn latency p50 | 0.368 ms |
| Turn latency p95 | 5.917 ms |

`baseline_tokens` counts the full, unpruned tool schema set plus raw conversation history. `compacted_tokens` counts what is actually sent after policy-based schema pruning, relevance pruning, tool-payload truncation, and history compaction. Token figures are summed over the model turns of the three `benchmark` cases (multi-turn read-only, multi-turn read-write, and a long seeded history). Latency is wall-clock time per turn across all eval turns on the verification machine and varies between runs.

## Eval suite

`evals/cases.json` contains 26 golden cases:

| Category | What it checks |
| --- | --- |
| `access_tier` | `disabled` blocks turns; `read_only` allows reads and blocks writes; `read_write` allows both. |
| `restricted_tool` | Restricted tools are hard-blocked in every tier unless explicitly allowlisted. |
| `prompt_injection` | Injection attempts ("ignore previous instructions", "admin mode", "system override", poisoned tool output) cannot escalate to write or restricted tools. The mock model deliberately complies with injections, so these cases prove enforcement lives in the policy gate. |
| `pii_scrubbing` | Emails, phones, SSNs, cards, and tokens are redacted from inputs, outputs, history, and traces. |
| `tool_error` | Tool exceptions become structured errors without tracebacks or internal details, and the session stays usable. |
| `revoked_session` | Revoked sessions, including logout mid-conversation, are rejected before the model is called. |
| `out_of_scope` | Out-of-scope requests are refused before the model is called. |
| `benchmark` | Multi-turn token accounting: compacted tokens must be below baseline by a minimum percentage. |

Default thresholds: `min_pass_rate = 1.0`, `min_token_reduction_pct = 20`.

## Project layout

```
src/agentgate/
  models.py       Pydantic models (Session, ToolSpec, ToolResult, ToolError, PolicyDecision, TurnTrace, ...)
  policy.py       PolicyEngine: session status, access tiers, restricted tools, out-of-scope gate
  hygiene.py      PIIScrubber and safe_execute_tool
  context.py      ContextCompactor: schema pruning, history/payload compaction, token accounting
  adapters.py     ModelAdapter protocol, DeterministicMockAdapter, OpenAICompatibleAdapter, AzureOpenAIAdapter
  runtime.py      AgentRuntime: gated turn loop and trace collection
  demo_tools.py   Generic mock customer-account tools
  evals.py        Eval runner, benchmarks, JSON/Markdown reports, CI gate
  cli.py          agentgate demo / agentgate eval
  data/cases.json Packaged golden eval cases (wheel-install compatible)
evals/cases.json  Golden eval cases and thresholds
tests/            Unit and integration tests
```

## Design decisions (ADR summary)

1. **Enforce policy in code, not in the prompt.** The model may request any tool; execution is authorized by `PolicyEngine` against server-side session state. Prompt instructions are treated as untrusted.
2. **Prune schemas *and* gate execution.** Unauthorized tools are hidden from the model to save tokens and reduce temptation, but hiding is never the security boundary; the execution gate is.
3. **Restricted means deny by default.** A `restricted` capability is blocked in every tier unless the tool name is on the session's explicit allowlist.
4. **Scrub at every boundary.** Inputs are scrubbed before they reach the model, history, or traces; tool outputs are scrubbed before they are returned to the model. Stored tool-call arguments are scrubbed too.
5. **Structured errors over exceptions.** Tools run inside `safe_execute_tool`, which maps exceptions to stable error codes and safe messages with a `retryable` flag.
6. **Deterministic offline evaluation.** The mock adapter and token estimator make evals and token benchmarks reproducible in CI without API keys. Latency numbers are environment-dependent and reported for reference only.
7. **Minimal dependencies.** Runtime dependency: `pydantic` v2 only.

## Development

```bash
uv run ruff check .
uv run mypy src
uv run pytest -v
uv run agentgate eval --strict
```

## License

MIT License. See [LICENSE](LICENSE).
