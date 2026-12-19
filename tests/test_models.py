import pytest
from pydantic import ValidationError

from agentgate.models import (
    AccessTier,
    Message,
    PolicyDecision,
    Session,
    SessionStatus,
    ToolCall,
    ToolCapability,
    ToolError,
    ToolResult,
    ToolSpec,
    TurnTrace,
)


def test_access_tier_values():
    assert [t.value for t in AccessTier] == ["disabled", "read_only", "read_write"]


def test_tool_capability_values():
    assert {c.value for c in ToolCapability} == {"read", "write", "restricted"}


def test_session_defaults_to_active():
    s = Session(session_id="s1", access_tier=AccessTier.READ_ONLY)
    assert s.status is SessionStatus.ACTIVE
    assert s.restricted_allowlist == []
    assert s.is_active


def test_session_revoked_is_not_active():
    s = Session(session_id="s1", access_tier="read_write", status="revoked")
    assert not s.is_active


def test_session_rejects_unknown_tier():
    with pytest.raises(ValidationError):
        Session(session_id="s1", access_tier="admin")


def test_tool_spec_exports_openai_function_schema():
    spec = ToolSpec(
        name="get_account_summary",
        description="Return the account summary.",
        capability=ToolCapability.READ,
        parameters={"type": "object", "properties": {}, "required": []},
        keywords=["summary"],
    )
    schema = spec.to_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_account_summary"
    assert schema["function"]["parameters"]["type"] == "object"


def test_policy_decision_is_structured():
    d = PolicyDecision(allowed=False, code="tier_read_only", reason="write blocked")
    assert d.allowed is False
    assert d.code == "tier_read_only"


def test_tool_result_ok_and_error_shapes():
    ok = ToolResult.success("get_account_summary", "balance: 10")
    assert ok.ok and ok.output == "balance: 10" and ok.error is None

    err = ToolResult.failure(
        "get_account_summary",
        ToolError(code="tool_exception", safe_message="The tool failed.", retryable=True),
    )
    assert not err.ok
    assert err.error is not None and err.error.retryable is True
    assert "tool_exception" in err.to_model_content()


def test_tool_call_defaults():
    call = ToolCall(name="get_account_summary")
    assert call.arguments == {}
    assert call.id


def test_message_roles_validated():
    m = Message(role="user", content="hi")
    assert m.role == "user"
    with pytest.raises(ValidationError):
        Message(role="narrator", content="hi")


def test_turn_trace_token_savings():
    trace = TurnTrace(
        session_id="s1",
        turn_index=0,
        baseline_tokens=200,
        compacted_tokens=50,
    )
    assert trace.tokens_saved == 150
    assert trace.token_reduction_pct == pytest.approx(75.0)
