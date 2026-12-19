# AgentGate v1 Implementation Plan

Follows TDD (Red-Green-Refactor), small focused modules, and Verification Before Completion.

## File Structure
- `pyproject.toml` — project metadata, `agentgate` CLI script, dev deps (`pytest`, `ruff`).
- `src/agentgate/__init__.py` — public package exports.
- `src/agentgate/models.py` — Pydantic data models (`Session`, `AccessTier`, `ToolSpec`, `ToolCapability`, `ToolCall`, `ToolResult`, `ToolError`, `PolicyDecision`, `TurnTrace`).
- `src/agentgate/policy.py` — `PolicyEngine` (session status, access tiers, restricted tools, out-of-scope gate).
- `src/agentgate/hygiene.py` — `PIIScrubber` and `safe_execute_tool` structured error wrapper.
- `src/agentgate/context.py` — `ContextCompactor` (schema pruning, history/payload compaction, baseline vs compacted token accounting).
- `src/agentgate/adapters.py` — `ModelAdapter` protocol, `DeterministicMockAdapter`, `OpenAICompatibleAdapter`.
- `src/agentgate/runtime.py` — `AgentRuntime` orchestrating the full gated turn loop and trace collection.
- `src/agentgate/demo_tools.py` — generic mock customer-account tools (`get_account_summary`, `list_recent_activity`, `update_notification_email`, `initiate_payout`).
- `src/agentgate/evals.py` — eval runner, benchmark calculator, Markdown/JSON report writer, CI gate.
- `src/agentgate/cli.py` — `agentgate demo` and `agentgate eval` commands.
- `evals/cases.json` — 20+ golden safety, policy, hygiene, and benchmark cases.
- `tests/` — unit + integration test suite mirroring each module.
- `.github/workflows/ci.yml` — runs `ruff check`, `pytest`, and `agentgate eval --strict`.
- `README.md` — architecture diagram, quickstart, reproducible benchmark table, and ADR summary.

## Tasks (TDD Order)
1. **Task 1 — Scaffold & Core Models** (`pyproject.toml`, `src/agentgate/models.py`, `tests/test_models.py`)
   - Verify: `uv run pytest tests/test_models.py`
2. **Task 2 — Policy & Access-Tier Engine** (`src/agentgate/policy.py`, `tests/test_policy.py`)
   - Red/Green tests for `disabled`, `read_only`, `read_write`, `restricted` blocks, revoked sessions, and out-of-scope refusal.
   - Verify: `uv run pytest tests/test_policy.py`
3. **Task 3 — Boundary Hygiene (PII Scrubbing & Structured Errors)** (`src/agentgate/hygiene.py`, `tests/test_hygiene.py`)
   - Red/Green tests for email/phone/SSN/card/token scrubbing and exception-to-`ToolError` isolation.
   - Verify: `uv run pytest tests/test_hygiene.py`
4. **Task 4 — Context & Token Compaction** (`src/agentgate/context.py`, `tests/test_context.py`)
   - Red/Green tests verifying unauthorized tool schemas are stripped, oversized outputs truncated, and `compacted_tokens < baseline_tokens` measured accurately.
   - Verify: `uv run pytest tests/test_context.py`
5. **Task 5 — Runtime, Mock/OpenAI Adapters & Demo Tools** (`src/agentgate/adapters.py`, `src/agentgate/demo_tools.py`, `src/agentgate/runtime.py`, `tests/test_runtime.py`)
   - Red/Green end-to-end turn tests covering allowed read, blocked write, prompt-injection refusal, tool failure recovery, and session revocation.
   - Verify: `uv run pytest tests/test_runtime.py`
6. **Task 6 — Eval & Benchmark Harness + CLI** (`src/agentgate/evals.py`, `evals/cases.json`, `src/agentgate/cli.py`, `tests/test_evals.py`)
   - Red/Green tests for eval scoring, regression threshold failure, and benchmark output.
   - Verify: `uv run pytest` + `uv run agentgate eval --strict` + `uv run agentgate demo`
7. **Task 7 — CI, Docs & Public GitHub Repo** (`.github/workflows/ci.yml`, `README.md`)
   - Full verification gate (`ruff check`, `pytest`, `agentgate eval --strict`), then create/push `alexblad/agentgate` and hand real benchmarks + repo URL to `@Personal Site PO`, `@SEO & AEO Desk`, and `@LinkedIn Strategist`.
