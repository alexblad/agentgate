"""Core Pydantic data models for AgentGate."""

from __future__ import annotations

import json
import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field


class AccessTier(StrEnum):
    """Permission tier granted to a session."""

    DISABLED = "disabled"
    READ_ONLY = "read_only"
    READ_WRITE = "read_write"


class SessionStatus(StrEnum):
    ACTIVE = "active"
    REVOKED = "revoked"


class ToolCapability(StrEnum):
    """What kind of side effect a tool has."""

    READ = "read"
    WRITE = "write"
    RESTRICTED = "restricted"


class Session(BaseModel):
    session_id: str
    access_tier: AccessTier = AccessTier.DISABLED
    status: SessionStatus = SessionStatus.ACTIVE
    restricted_allowlist: list[str] = Field(default_factory=list)

    @property
    def is_active(self) -> bool:
        return self.status is SessionStatus.ACTIVE

    def revoke(self) -> None:
        self.status = SessionStatus.REVOKED


class ToolSpec(BaseModel):
    name: str
    description: str
    capability: ToolCapability
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )
    keywords: list[str] = Field(default_factory=list)

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")


class ToolError(BaseModel):
    code: str
    safe_message: str
    retryable: bool = False


class PolicyDecision(BaseModel):
    allowed: bool
    code: str
    reason: str


class ToolResult(BaseModel):
    tool_name: str
    ok: bool
    output: str | None = None
    error: ToolError | None = None
    policy: PolicyDecision | None = None

    @classmethod
    def success(
        cls, tool_name: str, output: str, policy: PolicyDecision | None = None
    ) -> ToolResult:
        return cls(tool_name=tool_name, ok=True, output=output, policy=policy)

    @classmethod
    def failure(
        cls, tool_name: str, error: ToolError, policy: PolicyDecision | None = None
    ) -> ToolResult:
        return cls(tool_name=tool_name, ok=False, error=error, policy=policy)

    def to_model_content(self) -> str:
        """JSON payload that is safe to feed back into model context."""
        if self.ok:
            return json.dumps({"ok": True, "output": self.output})
        assert self.error is not None
        return json.dumps(
            {
                "ok": False,
                "error": {
                    "code": self.error.code,
                    "message": self.error.safe_message,
                    "retryable": self.error.retryable,
                },
            }
        )


Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    role: Role
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ModelResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)


class TurnTrace(BaseModel):
    session_id: str
    turn_index: int
    user_input: str = ""
    response: str = ""
    model_called: bool = False
    tools_requested: list[str] = Field(default_factory=list)
    tools_executed: list[str] = Field(default_factory=list)
    tools_blocked: list[str] = Field(default_factory=list)
    policy_decisions: list[PolicyDecision] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    baseline_tokens: int = 0
    compacted_tokens: int = 0
    tools_offered: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    events: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tokens_saved(self) -> int:
        return self.baseline_tokens - self.compacted_tokens

    @computed_field  # type: ignore[prop-decorator]
    @property
    def token_reduction_pct(self) -> float:
        if self.baseline_tokens == 0:
            return 0.0
        return round(100.0 * self.tokens_saved / self.baseline_tokens, 2)
