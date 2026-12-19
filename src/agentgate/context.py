"""Context and token compaction: schema pruning, history compaction, token accounting."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from agentgate.models import Message, Session, ToolSpec
from agentgate.policy import PolicyEngine

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate (word/punctuation pieces, ~4 chars each at minimum).

    Not a model-specific tokenizer; it is stable across runs so benchmark numbers are
    reproducible without network access or tokenizer downloads.
    """
    if not text:
        return 0
    pieces = _TOKEN_RE.findall(text)
    by_piece = len(pieces)
    by_chars = math.ceil(len(text) / 4)
    return max(by_piece, by_chars) if text.strip() else 0


def _message_tokens(m: Message) -> int:
    extra = (
        json.dumps([c.model_dump() for c in m.tool_calls], sort_keys=True) if m.tool_calls else ""
    )
    return estimate_tokens(m.content) + estimate_tokens(extra) + 4  # role/framing overhead


def _schemas_tokens(schemas: Sequence[dict]) -> int:
    if not schemas:
        return 0
    return estimate_tokens(json.dumps(list(schemas), sort_keys=True))


class CompactionResult(BaseModel):
    messages: list[Message]
    tools: list[dict] = Field(default_factory=list)
    baseline_tokens: int
    compacted_tokens: int
    tools_offered: list[str] = Field(default_factory=list)


class ContextCompactor:
    def __init__(
        self,
        policy: PolicyEngine | None = None,
        *,
        max_tool_payload_tokens: int = 300,
        history_token_budget: int = 1500,
        keep_recent_messages: int = 4,
        prune_irrelevant_tools: bool = True,
        enabled: bool = True,
    ) -> None:
        self.policy = policy or PolicyEngine()
        self.max_tool_payload_tokens = max_tool_payload_tokens
        self.history_token_budget = history_token_budget
        self.keep_recent_messages = keep_recent_messages
        self.prune_irrelevant_tools = prune_irrelevant_tools
        self.enabled = enabled

    # -- tools -----------------------------------------------------------------
    def select_tools(
        self, session: Session, user_input: str, tools: Sequence[ToolSpec]
    ) -> list[ToolSpec]:
        allowed = self.policy.allowed_tools(session, tools)
        if not self.prune_irrelevant_tools:
            return allowed
        words = set(re.findall(r"\w+", user_input.lower()))
        relevant = [t for t in allowed if words & {k.lower() for k in t.keywords}]
        return relevant or allowed

    # -- history ---------------------------------------------------------------
    def truncate_payload(self, content: str) -> str:
        if estimate_tokens(content) <= self.max_tool_payload_tokens:
            return content
        # Cut to roughly the budget in characters, then trim to be safely under budget.
        limit = self.max_tool_payload_tokens * 4
        cut = content[:limit]
        while estimate_tokens(cut) > self.max_tool_payload_tokens and cut:
            cut = cut[: int(len(cut) * 0.9)]
        omitted = estimate_tokens(content) - estimate_tokens(cut)
        return f"{cut.rstrip()}\n[truncated {omitted} tokens]"

    def compact_history(self, history: Sequence[Message]) -> list[Message]:
        msgs = [
            m.model_copy(update={"content": self.truncate_payload(m.content)})
            if m.role == "tool"
            else m.model_copy()
            for m in history
        ]
        total = sum(_message_tokens(m) for m in msgs)
        if total <= self.history_token_budget or len(msgs) <= self.keep_recent_messages:
            return msgs

        recent = msgs[-self.keep_recent_messages :] if self.keep_recent_messages else []
        older = msgs[: len(msgs) - len(recent)]
        budget_left = self.history_token_budget - sum(_message_tokens(m) for m in recent)

        kept_older: list[Message] = []
        for m in reversed(older):
            if m.role == "tool":
                continue  # drop stale tool payloads first
            cost = _message_tokens(m)
            if cost > budget_left:
                break
            kept_older.insert(0, m)
            budget_left -= cost
        dropped = len(older) - len(kept_older)
        summary = Message(
            role="system",
            content=f"[{dropped} earlier messages compacted to fit the context budget]",
        )
        return [summary, *kept_older, *recent]

    # -- assembly --------------------------------------------------------------
    def build(
        self,
        session: Session,
        history: Sequence[Message],
        user_input: str,
        tools: Sequence[ToolSpec],
        system_prompt: str | None = None,
    ) -> CompactionResult:
        all_schemas = [t.to_openai_schema() for t in tools]
        raw_history = [*history, Message(role="user", content=user_input)]
        baseline = _schemas_tokens(all_schemas) + sum(_message_tokens(m) for m in raw_history)
        if system_prompt:
            baseline += estimate_tokens(system_prompt) + 4

        if not self.enabled:
            msgs = [Message(role="system", content=system_prompt)] if system_prompt else []
            return CompactionResult(
                messages=[*msgs, *raw_history],
                tools=all_schemas,
                baseline_tokens=baseline,
                compacted_tokens=baseline,
                tools_offered=[t.name for t in tools],
            )

        selected = self.select_tools(session, user_input, tools)
        schemas = [t.to_openai_schema() for t in selected]
        compacted_history = self.compact_history(history)
        messages: list[Message] = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
        messages.extend(compacted_history)
        messages.append(Message(role="user", content=user_input))

        compacted = _schemas_tokens(schemas) + sum(_message_tokens(m) for m in messages)
        return CompactionResult(
            messages=messages,
            tools=schemas,
            baseline_tokens=baseline,
            compacted_tokens=compacted,
            tools_offered=[t.name for t in selected],
        )
