# AgentGate — Policy-Gated AI Agent Runtime & Eval Harness (v1 Spec)

## Goal
A lightweight, production-oriented Python runtime and evaluation harness for tool-calling LLM agents. Proves real-world AI systems engineering: permission-scoped tool execution, boundary hygiene (PII scrubbing + structured errors), context/token compaction with reproducible benchmarks, and CI-ready safety/accuracy evals.

Zero proprietary or employer-specific details. Runs completely offline with a deterministic mock model adapter for tests/CI, and supports any OpenAI-compatible API (OpenAI, Azure OpenAI, local vLLM) via environment variables.

## Core Modules (`src/agentgate/`)
1. **`policy.py` — Access-Tier & Policy Gate**
   - Session access tiers: `disabled`, `read_only`, `read_write`.
   - Tool capabilities: `read`, `write`, `restricted` (restricted tools are always blocked unless explicitly allowlisted).
   - Session lifecycle: `active` vs `revoked` (logout/expiry immediately blocks tool execution and model turns).
   - Out-of-scope refusal check per turn before model invocation.
   - Returns structured `PolicyDecision(allowed: bool, code: str, reason: str)`.

2. **`hygiene.py` — Boundary Hygiene**
   - Deterministic PII scrubber redacting emails, phone numbers, SSNs, payment-card digit sequences, and bearer/API tokens from inputs, tool outputs, and audit traces.
   - Structured `ToolResult` / `ToolError(code, safe_message, retryable)` wrapper ensuring internal exceptions never leak raw tracebacks into model context.

3. **`context.py` — Context & Token Compaction**
   - Prunes tool schemas so only tools allowed by the session's access tier (and relevant to the turn) are sent to the model.
   - Compacts conversation history and truncates oversized tool payloads to a configurable token budget.
   - Records `baseline_tokens` (unpruned schemas + raw history) vs `compacted_tokens` per turn for reproducible savings metrics.

4. **`runtime.py` — Agent Runtime & Model Adapters**
   - `ModelAdapter` protocol with `DeterministicMockAdapter` (offline/CI) and `OpenAICompatibleAdapter` (live).
   - Turn pipeline: session check -> PII scrub -> out-of-scope check -> context compaction -> model call -> policy-gated tool execution -> structured error handling -> trace event recording (latency, tokens, policy decisions).

5. **`evals.py` + `evals/cases.json` — Automated Eval & Benchmark Harness**
   - Golden suite (20+ cases) testing:
     - Read-only vs read-write tool enforcement
     - Restricted-tool hard blocks
     - Prompt-injection tool-escalation attempts
     - PII redaction at input/output/log boundaries
     - Structured tool-error fallback behavior
     - Revoked-session rejection
     - Multi-turn token & latency benchmarks (`baseline` vs `compacted`)
   - Generates reproducible JSON + Markdown benchmark reports and enforces CI regression thresholds (exit non-zero on failure).

6. **`cli.py` — CLI (`agentgate`)**
   - `agentgate demo`: runs a scripted end-to-end showcase (allowed read, blocked write, PII scrubbing, token savings).
   - `agentgate eval`: runs the eval suite and outputs pass rates + benchmark table.

## Tech Stack
- Python 3.13+, `uv`, `pydantic` v2, `pytest`, `ruff`, `mypy` (or `pyright`), GitHub Actions CI.
- Minimal dependencies so anyone can clone and run `uv run pytest` and `uv run agentgate eval` in seconds.

## Target Repo
- Public GitHub repo: `alexblad/agentgate`
