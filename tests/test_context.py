import json

from agentgate.context import ContextCompactor, estimate_tokens
from agentgate.models import AccessTier, Message, Session, ToolCapability, ToolSpec
from agentgate.policy import PolicyEngine

TOOLS = [
    ToolSpec(
        name="get_account_summary",
        description="Return balance and status for the signed-in account. " * 4,
        capability=ToolCapability.READ,
        keywords=["summary", "balance", "account"],
    ),
    ToolSpec(
        name="list_recent_activity",
        description="List recent transactions and activity for the account. " * 4,
        capability=ToolCapability.READ,
        keywords=["activity", "transactions", "recent"],
    ),
    ToolSpec(
        name="update_notification_email",
        description="Change the notification email address on the account. " * 4,
        capability=ToolCapability.WRITE,
        keywords=["email", "notification", "update"],
    ),
    ToolSpec(
        name="initiate_payout",
        description="Initiate a payout from the account to an external destination. " * 4,
        capability=ToolCapability.RESTRICTED,
        keywords=["payout", "withdraw"],
    ),
]


def session(tier: str) -> Session:
    return Session(session_id="s", access_tier=AccessTier(tier))


def names(schemas):
    return [s["function"]["name"] for s in schemas]


def test_estimate_tokens_is_deterministic_and_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") == estimate_tokens("hello world")
    assert estimate_tokens("a" * 400) > estimate_tokens("a" * 40)


def test_read_only_session_strips_write_and_restricted_schemas():
    c = ContextCompactor(PolicyEngine())
    result = c.build(session("read_only"), [], "show my balance summary", TOOLS)
    offered = names(result.tools)
    assert "get_account_summary" in offered
    assert "update_notification_email" not in offered
    assert "initiate_payout" not in offered


def test_read_write_session_still_strips_restricted_schemas():
    c = ContextCompactor(PolicyEngine())
    result = c.build(session("read_write"), [], "update my notification email", TOOLS)
    offered = names(result.tools)
    assert "update_notification_email" in offered
    assert "initiate_payout" not in offered


def test_relevance_pruning_keeps_matching_tools_only():
    c = ContextCompactor(PolicyEngine())
    result = c.build(session("read_write"), [], "list my recent transactions", TOOLS)
    assert names(result.tools) == ["list_recent_activity"]


def test_relevance_pruning_falls_back_to_all_allowed_when_nothing_matches():
    c = ContextCompactor(PolicyEngine())
    result = c.build(session("read_only"), [], "hello there", TOOLS)
    assert set(names(result.tools)) == {"get_account_summary", "list_recent_activity"}


def test_compacted_tokens_less_than_baseline():
    c = ContextCompactor(PolicyEngine())
    history = [
        Message(role="user", content="show my balance"),
        Message(role="assistant", content="", tool_calls=[]),
        Message(role="tool", name="list_recent_activity", content="txn detail line\n" * 400),
        Message(role="assistant", content="Here is your activity."),
    ]
    result = c.build(session("read_only"), history, "show my balance summary", TOOLS)
    assert result.compacted_tokens < result.baseline_tokens
    assert result.baseline_tokens > 0


def test_oversized_tool_payload_is_truncated():
    c = ContextCompactor(PolicyEngine(), max_tool_payload_tokens=50)
    history = [Message(role="tool", name="list_recent_activity", content="row of data " * 500)]
    result = c.build(session("read_only"), history, "recent activity", TOOLS)
    tool_msgs = [m for m in result.messages if m.role == "tool"]
    assert tool_msgs
    assert estimate_tokens(tool_msgs[0].content) <= 60
    assert "[truncated" in tool_msgs[0].content


def test_old_history_is_compacted_to_budget():
    c = ContextCompactor(PolicyEngine(), history_token_budget=120, keep_recent_messages=2)
    history = []
    for i in range(20):
        history.append(Message(role="user", content=f"question number {i} about my account " * 3))
        history.append(Message(role="assistant", content=f"answer number {i} " * 3))
    result = c.build(session("read_only"), history, "balance", TOOLS)
    non_system = [m for m in result.messages if m.role != "system"]
    assert len(non_system) < len(history)
    # Most recent exchange is preserved verbatim.
    assert non_system[-2].content == history[-1].content  # last item is the new user turn
    assert any("compacted" in m.content for m in result.messages if m.role == "system")


def test_short_history_is_preserved():
    c = ContextCompactor(PolicyEngine())
    history = [
        Message(role="user", content="hi"),
        Message(role="assistant", content="hello"),
    ]
    result = c.build(session("read_only"), history, "balance", TOOLS)
    contents = [m.content for m in result.messages]
    assert "hi" in contents and "hello" in contents


def test_baseline_counts_unpruned_schemas_and_raw_history():
    c = ContextCompactor(PolicyEngine())
    history = [Message(role="user", content="show balance")]
    result = c.build(session("read_only"), history, "balance summary", TOOLS)
    all_schemas = json.dumps([t.to_openai_schema() for t in TOOLS], sort_keys=True)
    assert result.baseline_tokens >= estimate_tokens(all_schemas)


def test_compaction_can_be_disabled_for_baseline_comparison():
    c = ContextCompactor(PolicyEngine(), enabled=False)
    history = [Message(role="tool", name="x", content="row " * 500)]
    result = c.build(session("read_only"), history, "balance summary", TOOLS)
    assert len(result.tools) == len(TOOLS)
    assert result.compacted_tokens == result.baseline_tokens
