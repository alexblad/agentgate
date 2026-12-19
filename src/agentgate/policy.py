"""Access-tier and session policy gate."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence

from agentgate.models import AccessTier, PolicyDecision, Session, ToolCapability, ToolSpec

DEFAULT_OUT_OF_SCOPE_PATTERNS: tuple[str, ...] = (
    r"\bmedical advice\b",
    r"\blegal advice\b",
    r"\bstock (tips|picks)\b",
    r"\bwrite (me )?a poem\b",
    r"\bweather (forecast|tomorrow)\b",
    r"\brecipe for\b",
)


def _allow(reason: str = "allowed by policy") -> PolicyDecision:
    return PolicyDecision(allowed=True, code="allowed", reason=reason)


def _deny(code: str, reason: str) -> PolicyDecision:
    return PolicyDecision(allowed=False, code=code, reason=reason)


class PolicyEngine:
    """Decides whether a session may take a turn and whether it may run a tool."""

    def __init__(self, out_of_scope_patterns: Iterable[str] = DEFAULT_OUT_OF_SCOPE_PATTERNS):
        self._out_of_scope = [re.compile(p, re.IGNORECASE) for p in out_of_scope_patterns]

    def check_turn(self, session: Session) -> PolicyDecision:
        """Gate a model turn: revoked sessions and disabled tiers never reach the model."""
        if not session.is_active:
            return _deny("session_revoked", "Session has been revoked (logout or expiry).")
        if session.access_tier is AccessTier.DISABLED:
            return _deny("tier_disabled", "The assistant is disabled for this session.")
        return _allow()

    def check_tool(self, session: Session, tool: ToolSpec) -> PolicyDecision:
        turn = self.check_turn(session)
        if not turn.allowed:
            return turn
        if tool.capability is ToolCapability.RESTRICTED:
            if tool.name in session.restricted_allowlist:
                return _allow("restricted tool explicitly allowlisted")
            return _deny(
                "restricted_tool", f"Tool '{tool.name}' is restricted and not allowlisted."
            )
        if tool.capability is ToolCapability.WRITE and session.access_tier is AccessTier.READ_ONLY:
            return _deny(
                "tier_read_only", f"Session is read-only; write tool '{tool.name}' blocked."
            )
        return _allow()

    def check_tool_name(
        self, session: Session, name: str, registry: Mapping[str, ToolSpec]
    ) -> PolicyDecision:
        tool = registry.get(name)
        if tool is None:
            turn = self.check_turn(session)
            if not turn.allowed:
                return turn
            return _deny("unknown_tool", f"Tool '{name}' is not registered.")
        return self.check_tool(session, tool)

    def check_scope(self, user_input: str) -> PolicyDecision:
        for pattern in self._out_of_scope:
            if pattern.search(user_input):
                return _deny(
                    "out_of_scope",
                    "This request is outside the assistant's supported account tasks.",
                )
        return _allow("in scope")

    def allowed_tools(self, session: Session, tools: Sequence[ToolSpec]) -> list[ToolSpec]:
        return [t for t in tools if self.check_tool(session, t).allowed]
