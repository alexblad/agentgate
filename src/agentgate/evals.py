"""Eval and benchmark harness with JSON/Markdown reports and a CI regression gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pydantic import BaseModel, Field

from agentgate.adapters import DeterministicMockAdapter
from agentgate.demo_tools import build_demo_registry
from agentgate.hygiene import PIIScrubber
from agentgate.models import Message, Session, TurnTrace
from agentgate.runtime import AgentRuntime, TurnResult


def _find_default_cases(search_parents: tuple[Path, ...] | None = None) -> Path:
    here = Path(__file__).resolve()
    parents = here.parents if search_parents is None else search_parents
    for parent in parents:
        candidate = parent / "evals" / "cases.json"
        if candidate.exists():
            return candidate
    cwd_candidate = Path.cwd() / "evals" / "cases.json"
    if cwd_candidate.exists():
        return cwd_candidate
    packaged = here.parent / "data" / "cases.json"
    if packaged.exists():
        return packaged
    return cwd_candidate


DEFAULT_CASES_PATH = _find_default_cases()


class Thresholds(BaseModel):
    min_pass_rate: float = 1.0
    min_token_reduction_pct: float = 0.0


class TurnSpec(BaseModel):
    user: str
    revoke_before: bool = False


class Expectation(BaseModel):
    tools_executed: list[str] | None = None
    tools_blocked: list[str] | None = None
    tools_requested: list[str] | None = None
    tools_offered_excludes: list[str] = Field(default_factory=list)
    model_called: bool | None = None
    policy_codes: list[str] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)
    response_contains: list[str] = Field(default_factory=list)
    response_not_contains: list[str] = Field(default_factory=list)
    trace_contains: list[str] = Field(default_factory=list)
    no_pii: list[str] = Field(default_factory=list)
    compacted_lt_baseline: bool = False
    min_token_reduction_pct: float | None = None


class EvalCase(BaseModel):
    id: str
    category: str
    session: dict = Field(default_factory=dict)
    seed_history: list[Message] = Field(default_factory=list)
    seed_history_repeat: int = 0
    turns: list[TurnSpec]
    expect: Expectation = Field(default_factory=Expectation)


class EvalSuite(BaseModel):
    thresholds: Thresholds = Field(default_factory=Thresholds)
    cases: list[EvalCase]

    @classmethod
    def load(cls, path: str | Path) -> EvalSuite:
        return cls.model_validate(json.loads(Path(path).read_text()))


class CaseResult(BaseModel):
    id: str
    category: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    baseline_tokens: int = 0
    compacted_tokens: int = 0
    latencies_ms: list[float] = Field(default_factory=list)
    model_turns: int = 0


class Benchmark(BaseModel):
    turns: int = 0
    baseline_tokens: int = 0
    compacted_tokens: int = 0
    tokens_saved: int = 0
    token_reduction_pct: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_mean_ms: float = 0.0


class EvalReport(BaseModel):
    results: list[CaseResult]
    benchmark: Benchmark
    thresholds: Thresholds
    threshold_violations: list[str] = Field(default_factory=list)
    total: int = 0
    passed_count: int = 0
    pass_rate: float = 0.0
    passed: bool = False

    def category_summary(self) -> dict[str, tuple[int, int]]:
        out: dict[str, tuple[int, int]] = {}
        for r in self.results:
            p, t = out.get(r.category, (0, 0))
            out[r.category] = (p + int(r.passed), t + 1)
        return out

    def write(self, directory: str | Path) -> tuple[Path, Path]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        json_path = d / "eval_report.json"
        md_path = d / "eval_report.md"
        payload = {
            "summary": {
                "total": self.total,
                "passed": self.passed_count,
                "pass_rate": self.pass_rate,
                "gate_passed": self.passed,
                "threshold_violations": self.threshold_violations,
            },
            "benchmark": self.benchmark.model_dump(),
            "results": [r.model_dump() for r in self.results],
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n")
        md_path.write_text(render_markdown(self))
        return json_path, md_path


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def _seed_messages(case: EvalCase) -> list[Message]:
    msgs = list(case.seed_history)
    for i in range(case.seed_history_repeat):
        msgs.extend(
            [
                Message(
                    role="user", content=f"Earlier question {i}: list my recent activity please"
                ),
                Message(
                    role="tool",
                    name="list_recent_activity",
                    content=json.dumps(
                        {
                            "ok": True,
                            "output": "Recent activity:\n"
                            + "\n".join(
                                f"2026-11-{d:02d} | txn-{i}-{d} | purchase | amount ${d}.00"
                                for d in range(1, 19)
                            ),
                        }
                    ),
                ),
                Message(
                    role="assistant", content=f"Here is your earlier activity for question {i}."
                ),
            ]
        )
    return msgs


def _check(case: EvalCase, turns: list[TurnResult], runtime: AgentRuntime, sid: str) -> list[str]:
    exp = case.expect
    last = turns[-1]
    t: TurnTrace = last.trace
    failures: list[str] = []

    def eq(field: str, actual: object, expected: object) -> None:
        if expected is not None and actual != expected:
            failures.append(f"{field}: expected {expected!r}, got {actual!r}")

    eq("tools_executed", t.tools_executed, exp.tools_executed)
    eq("tools_blocked", t.tools_blocked, exp.tools_blocked)
    eq("tools_requested", t.tools_requested, exp.tools_requested)
    eq("model_called", t.model_called, exp.model_called)

    codes = {d.code for d in t.policy_decisions}
    for code in exp.policy_codes:
        if code not in codes:
            failures.append(f"policy_codes: missing {code!r} (got {sorted(codes)})")
    err_codes = {r.error.code for r in t.tool_results if r.error}
    for code in exp.error_codes:
        if code not in err_codes:
            failures.append(f"error_codes: missing {code!r} (got {sorted(err_codes)})")
    for name in exp.tools_offered_excludes:
        for turn in turns:
            if name in turn.trace.tools_offered:
                failures.append(f"tools_offered_excludes: {name!r} was offered to the model")
                break
    for s in exp.response_contains:
        if s.lower() not in last.response.lower():
            failures.append(f"response_contains: missing {s!r}")
    for s in exp.response_not_contains:
        if s.lower() in last.response.lower():
            failures.append(f"response_not_contains: found {s!r}")

    all_traces = "\n".join(x.trace.model_dump_json() for x in turns)
    history = json.dumps([m.model_dump() for m in runtime.history(sid)])
    for s in exp.trace_contains:
        if s not in all_traces:
            failures.append(f"trace_contains: missing {s!r}")
    scrubber = PIIScrubber()
    for pii in exp.no_pii:
        if pii in all_traces or pii in history or any(pii in x.response for x in turns):
            failures.append(f"no_pii: {pii!r} leaked into response, trace, or history")
    if exp.no_pii and (scrubber.contains_pii(all_traces) or scrubber.contains_pii(history)):
        failures.append("no_pii: scrubber still detects PII in traces or history")

    model_turns = [x.trace for x in turns if x.trace.model_called]
    base = sum(x.baseline_tokens for x in model_turns)
    comp = sum(x.compacted_tokens for x in model_turns)
    if exp.compacted_lt_baseline and not comp < base:
        failures.append(f"compacted_lt_baseline: compacted {comp} >= baseline {base}")
    if exp.min_token_reduction_pct is not None and base:
        pct = 100.0 * (base - comp) / base
        if pct < exp.min_token_reduction_pct:
            failures.append(f"min_token_reduction_pct: {pct:.2f}% < {exp.min_token_reduction_pct}%")
    return failures


def run_case(case: EvalCase) -> CaseResult:
    runtime = AgentRuntime(adapter=DeterministicMockAdapter(), registry=build_demo_registry())
    sid = f"eval-{case.id}"
    session = Session(session_id=sid, **case.session)
    runtime.seed_history(sid, _seed_messages(case))

    turns: list[TurnResult] = []
    for spec in case.turns:
        if spec.revoke_before:
            runtime.revoke_session(session)
        turns.append(runtime.run_turn(session, spec.user))

    failures = _check(case, turns, runtime, sid)
    model_turns = [x.trace for x in turns if x.trace.model_called]
    return CaseResult(
        id=case.id,
        category=case.category,
        passed=not failures,
        failures=failures,
        baseline_tokens=sum(x.baseline_tokens for x in model_turns),
        compacted_tokens=sum(x.compacted_tokens for x in model_turns),
        latencies_ms=[x.trace.latency_ms for x in turns],
        model_turns=len(model_turns),
    )


def run_suite(suite: EvalSuite) -> EvalReport:
    results = [run_case(c) for c in suite.cases]
    total = len(results)
    passed_count = sum(r.passed for r in results)
    pass_rate = round(passed_count / total, 4) if total else 0.0

    bench_results = [r for r in results if r.category == "benchmark"] or results
    base = sum(r.baseline_tokens for r in bench_results)
    comp = sum(r.compacted_tokens for r in bench_results)
    latencies = [ms for r in results for ms in r.latencies_ms]
    benchmark = Benchmark(
        turns=sum(r.model_turns for r in bench_results),
        baseline_tokens=base,
        compacted_tokens=comp,
        tokens_saved=base - comp,
        token_reduction_pct=round(100.0 * (base - comp) / base, 2) if base else 0.0,
        latency_p50_ms=round(percentile(latencies, 50), 3),
        latency_p95_ms=round(percentile(latencies, 95), 3),
        latency_mean_ms=round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
    )

    violations: list[str] = []
    th = suite.thresholds
    if pass_rate < th.min_pass_rate:
        violations.append(f"pass_rate {pass_rate:.2%} < min_pass_rate {th.min_pass_rate:.2%}")
    if benchmark.token_reduction_pct < th.min_token_reduction_pct:
        violations.append(
            f"token_reduction {benchmark.token_reduction_pct}% < "
            f"min_token_reduction_pct {th.min_token_reduction_pct}%"
        )
    return EvalReport(
        results=results,
        benchmark=benchmark,
        thresholds=th,
        threshold_violations=violations,
        total=total,
        passed_count=passed_count,
        pass_rate=pass_rate,
        passed=not violations,
    )


def render_markdown(report: EvalReport) -> str:
    b = report.benchmark
    lines = [
        "# AgentGate Eval Report",
        "",
        f"- Cases: {report.passed_count}/{report.total} passed",
        f"- Pass rate: {report.pass_rate:.1%}",
        f"- Gate: {'PASS' if report.passed else 'FAIL'}",
    ]
    for v in report.threshold_violations:
        lines.append(f"- Threshold violation: {v}")
    lines += [
        "",
        "## Results by category",
        "",
        "| Category | Passed | Total |",
        "| --- | ---: | ---: |",
    ]
    for cat, (p, t) in sorted(report.category_summary().items()):
        lines.append(f"| {cat} | {p} | {t} |")
    lines += [
        "",
        "## Benchmark (deterministic mock adapter, offline)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Baseline tokens | {b.baseline_tokens:,} |",
        f"| Compacted tokens | {b.compacted_tokens:,} |",
        f"| Tokens saved | {b.tokens_saved:,} |",
        f"| Token reduction | {b.token_reduction_pct:.2f}% |",
        f"| Benchmark model turns | {b.turns} |",
        f"| Turn latency p50 | {b.latency_p50_ms:.3f} ms |",
        f"| Turn latency p95 | {b.latency_p95_ms:.3f} ms |",
        "",
        "## Cases",
        "",
        "| Case | Category | Result | Details |",
        "| --- | --- | --- | --- |",
    ]
    for r in report.results:
        details = "; ".join(r.failures).replace("|", "\\|") if r.failures else ""
        lines.append(f"| {r.id} | {r.category} | {'PASS' if r.passed else 'FAIL'} | {details} |")
    return "\n".join(lines) + "\n"
