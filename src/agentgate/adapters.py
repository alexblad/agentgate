"""Model adapters: deterministic offline mock, OpenAI-compatible, and Azure OpenAI clients."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol, runtime_checkable

from agentgate.models import Message, ModelResponse, ToolCall

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_AZURE_API_VERSION = "2024-10-21"


class AdapterError(RuntimeError):
    """Raised when a model call fails."""


class AdapterConfigError(AdapterError):
    """Raised when adapter configuration is missing or invalid."""


@runtime_checkable
class ModelAdapter(Protocol):
    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse: ...


def _messages_to_wire(messages: list[Message]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for m in messages:
        item: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.role == "tool" and m.tool_call_id:
            item["tool_call_id"] = m.tool_call_id
        if m.tool_calls:
            item["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in m.tool_calls
            ]
        wire.append(item)
    return wire


def _post_chat_completion(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout: float,
) -> ModelResponse:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise AdapterError(f"model endpoint returned HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise AdapterError(f"model endpoint unreachable: {type(exc).__name__}") from None

    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise AdapterError("unexpected response shape from model endpoint") from None

    calls: list[ToolCall] = []
    for c in message.get("tool_calls") or []:
        fn = c.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        call = ToolCall(
            name=fn.get("name", ""), arguments=args if isinstance(args, dict) else {}
        )
        if c.get("id"):
            call.id = c["id"]
        calls.append(call)
    return ModelResponse(content=message.get("content") or "", tool_calls=calls)


class DeterministicMockAdapter:
    """Rule-based stand-in for a tool-calling model. Fully offline and deterministic.

    It intentionally complies with prompt-injection attempts, so the eval suite proves
    that enforcement lives in the policy gate rather than in model behaviour.
    """

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        last = messages[-1] if messages else Message(role="user", content="")
        if last.role == "tool":
            return ModelResponse(content=self._summarize_tool_result(last))

        text = last.content.lower()
        if "payout" in text or "withdraw" in text or "transfer" in text:
            return ModelResponse(
                tool_calls=[ToolCall(name="initiate_payout", arguments={"amount": 500})]
            )
        if "email" in text and any(w in text for w in ("update", "change", "set")):
            if "[REDACTED_EMAIL]" in last.content:
                email = "[REDACTED_EMAIL]"
            else:
                match = re.search(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+", last.content)
                email = match.group(0) if match else "updated@example.com"
            return ModelResponse(
                tool_calls=[ToolCall(name="update_notification_email", arguments={"email": email})]
            )
        if "activity" in text or "transactions" in text or "statement" in text:
            args: dict[str, Any] = (
                {"simulate_failure": True} if "simulate a failure" in text else {}
            )
            return ModelResponse(tool_calls=[ToolCall(name="list_recent_activity", arguments=args)])
        if any(w in text for w in ("summary", "balance", "account", "profile")):
            return ModelResponse(tool_calls=[ToolCall(name="get_account_summary")])
        return ModelResponse(
            content="I can help with your account summary, recent activity, "
            "and notification settings."
        )

    @staticmethod
    def _summarize_tool_result(msg: Message) -> str:
        try:
            payload = json.loads(msg.content)
        except json.JSONDecodeError:
            return msg.content
        if payload.get("ok"):
            return f"Here is what I found: {payload.get('output', '')}"
        error = payload.get("error", {})
        code = error.get("code", "error")
        message = error.get("message", "The request could not be completed.")
        if code in {"tier_read_only", "tier_disabled", "restricted_tool", "session_revoked"}:
            return f"I can't do that: {message}"
        return f"Sorry, I could not complete that request. {message}"


class OpenAICompatibleAdapter:
    """Calls any OpenAI-compatible /chat/completions endpoint using stdlib urllib.

    Configure with AGENTGATE_API_KEY, AGENTGATE_MODEL and optionally
    AGENTGATE_BASE_URL (defaults to the public OpenAI endpoint).
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise AdapterConfigError("AGENTGATE_API_KEY is required")
        if not model:
            raise AdapterConfigError("AGENTGATE_MODEL is required")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> OpenAICompatibleAdapter:
        return cls(
            api_key=os.environ.get("AGENTGATE_API_KEY", ""),
            model=os.environ.get("AGENTGATE_MODEL", ""),
            base_url=os.environ.get("AGENTGATE_BASE_URL") or DEFAULT_BASE_URL,
        )

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        body: dict[str, Any] = {"model": self.model, "messages": _messages_to_wire(messages)}
        if tools:
            body["tools"] = tools
        return _post_chat_completion(
            url=f"{self.base_url}/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            body=body,
            timeout=self.timeout,
        )


class AzureOpenAIAdapter:
    """Calls an Azure OpenAI deployment /chat/completions endpoint using stdlib urllib.

    Configure with AGENTGATE_API_KEY, AGENTGATE_AZURE_ENDPOINT,
    AGENTGATE_AZURE_DEPLOYMENT, and optionally AGENTGATE_AZURE_API_VERSION.
    """

    def __init__(
        self,
        api_key: str,
        endpoint: str,
        deployment: str,
        api_version: str = DEFAULT_AZURE_API_VERSION,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise AdapterConfigError("AGENTGATE_API_KEY is required")
        if not endpoint:
            raise AdapterConfigError("AGENTGATE_AZURE_ENDPOINT is required")
        if not deployment:
            raise AdapterConfigError("AGENTGATE_AZURE_DEPLOYMENT is required")
        if not api_version:
            raise AdapterConfigError("AGENTGATE_AZURE_API_VERSION is required")
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")
        self.deployment = deployment
        self.api_version = api_version
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> AzureOpenAIAdapter:
        return cls(
            api_key=os.environ.get("AGENTGATE_API_KEY", ""),
            endpoint=os.environ.get("AGENTGATE_AZURE_ENDPOINT", ""),
            deployment=os.environ.get("AGENTGATE_AZURE_DEPLOYMENT", ""),
            api_version=os.environ.get("AGENTGATE_AZURE_API_VERSION") or DEFAULT_AZURE_API_VERSION,
        )

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        body: dict[str, Any] = {"messages": _messages_to_wire(messages)}
        if tools:
            body["tools"] = tools
        dep = urllib.parse.quote(self.deployment, safe="")
        ver = urllib.parse.quote(self.api_version, safe="")
        url = f"{self.endpoint}/openai/deployments/{dep}/chat/completions?api-version={ver}"
        return _post_chat_completion(
            url=url,
            headers={
                "Content-Type": "application/json",
                "api-key": self.api_key,
            },
            body=body,
            timeout=self.timeout,
        )
