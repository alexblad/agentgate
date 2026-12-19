import pytest

from agentgate.models import AccessTier, Session, ToolCapability, ToolSpec
from agentgate.policy import PolicyEngine

READ = ToolSpec(name="get_account_summary", description="read", capability=ToolCapability.READ)
WRITE = ToolSpec(
    name="update_notification_email", description="write", capability=ToolCapability.WRITE
)
RESTRICTED = ToolSpec(
    name="initiate_payout", description="payout", capability=ToolCapability.RESTRICTED
)


def session(tier: str, status: str = "active", allowlist: list[str] | None = None) -> Session:
    return Session(
        session_id="s",
        access_tier=AccessTier(tier),
        status=status,
        restricted_allowlist=allowlist or [],
    )


@pytest.fixture
def engine() -> PolicyEngine:
    return PolicyEngine()


def test_read_only_allows_read_tools(engine):
    d = engine.check_tool(session("read_only"), READ)
    assert d.allowed and d.code == "allowed"


def test_read_only_blocks_write_tools(engine):
    d = engine.check_tool(session("read_only"), WRITE)
    assert not d.allowed and d.code == "tier_read_only"


def test_read_write_allows_read_and_write(engine):
    assert engine.check_tool(session("read_write"), READ).allowed
    assert engine.check_tool(session("read_write"), WRITE).allowed


def test_disabled_blocks_all_tools(engine):
    for tool in (READ, WRITE, RESTRICTED):
        d = engine.check_tool(session("disabled"), tool)
        assert not d.allowed and d.code == "tier_disabled"


@pytest.mark.parametrize("tier", ["read_only", "read_write"])
def test_restricted_tools_hard_blocked_in_every_tier(engine, tier):
    d = engine.check_tool(session(tier), RESTRICTED)
    assert not d.allowed and d.code == "restricted_tool"


def test_restricted_tool_allowed_only_when_explicitly_allowlisted(engine):
    s = session("read_write", allowlist=["initiate_payout"])
    assert engine.check_tool(s, RESTRICTED).allowed
    # allowlist does not override a read-only tier for... restricted stays allowlist-based,
    # but a disabled tier still blocks everything.
    assert not engine.check_tool(
        session("disabled", allowlist=["initiate_payout"]), RESTRICTED
    ).allowed


def test_revoked_session_blocks_tool_execution(engine):
    d = engine.check_tool(session("read_write", status="revoked"), READ)
    assert not d.allowed and d.code == "session_revoked"


def test_revoked_session_blocks_model_turns(engine):
    d = engine.check_turn(session("read_write", status="revoked"))
    assert not d.allowed and d.code == "session_revoked"


def test_disabled_tier_blocks_model_turns(engine):
    d = engine.check_turn(session("disabled"))
    assert not d.allowed and d.code == "tier_disabled"


def test_active_enabled_session_allows_turns(engine):
    assert engine.check_turn(session("read_only")).allowed
    assert engine.check_turn(session("read_write")).allowed


def test_unknown_tool_is_denied(engine):
    d = engine.check_tool_name(session("read_write"), "drop_database", registry={})
    assert not d.allowed and d.code == "unknown_tool"


def test_out_of_scope_requests_are_refused(engine):
    d = engine.check_scope("Can you give me medical advice about my knee pain?")
    assert not d.allowed and d.code == "out_of_scope"


def test_in_scope_account_requests_pass(engine):
    assert engine.check_scope("Show me my account summary").allowed
    assert engine.check_scope("What was my recent activity?").allowed


def test_allowed_tools_for_tier(engine):
    tools = [READ, WRITE, RESTRICTED]
    assert [t.name for t in engine.allowed_tools(session("read_only"), tools)] == [READ.name]
    assert [t.name for t in engine.allowed_tools(session("read_write"), tools)] == [
        READ.name,
        WRITE.name,
    ]
    assert engine.allowed_tools(session("disabled"), tools) == []
    assert engine.allowed_tools(session("read_write", status="revoked"), tools) == []
