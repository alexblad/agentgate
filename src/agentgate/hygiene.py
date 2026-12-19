"""Boundary hygiene: deterministic PII scrubbing and structured tool errors."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from agentgate.models import ToolError, ToolResult

# Order matters: tokens and structured identifiers are matched before looser digit runs.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_TOKEN]",
        re.compile(
            r"(?i:\bbearer\s+)[A-Za-z0-9\-._~+/]+=*"
            r"|\bsk-[A-Za-z0-9_\-]{16,}"
            r"|\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}"
            r"|\bAKIA[0-9A-Z]{16}\b"
            r"|\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"
        ),
    ),
    (
        "[REDACTED_EMAIL]",
        re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    ),
    ("[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "[REDACTED_CARD]",
        re.compile(r"\b(?:\d[ \-]?){12,18}\d\b"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(r"(?<!\w)(?:\+?1[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}(?!\w)"),
    ),
)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class PIIScrubber:
    """Redacts emails, phone numbers, SSNs, payment cards, and bearer/API tokens."""

    def scrub(self, text: str) -> str:
        scrubbed, _ = self.scrub_with_map(text)
        return scrubbed

    def scrub_with_map(self, text: str) -> tuple[str, dict[str, list[str]]]:
        """Scrub text and return a per-turn map of redaction labels to raw values.

        The returned map is intended only for ephemeral in-memory use when an
        authorized write tool explicitly opts in to raw argument passthrough.
        """
        pii_map: dict[str, list[str]] = {}
        if not text:
            return text, pii_map

        for label, pattern in _PATTERNS:
            if label == "[REDACTED_CARD]":
                def _card_sub(match: re.Match[str], lbl: str = label) -> str:
                    repl = self._card_replacement(match)
                    if repl == lbl:
                        pii_map.setdefault(lbl, []).append(match.group(0))
                    return repl

                text = pattern.sub(_card_sub, text)
            elif label == "[REDACTED_TOKEN]":
                def _token_sub(match: re.Match[str], lbl: str = label) -> str:
                    repl = self._token_replacement(match)
                    pii_map.setdefault(lbl, []).append(match.group(0))
                    return repl

                text = pattern.sub(_token_sub, text)
            else:
                def _std_sub(match: re.Match[str], lbl: str = label) -> str:
                    pii_map.setdefault(lbl, []).append(match.group(0))
                    return lbl

                text = pattern.sub(_std_sub, text)
        return text, pii_map

    def restore_placeholders(self, value: Any, pii_map: dict[str, list[str]]) -> Any:
        """Replace redaction placeholders in *value* using an ephemeral per-turn map."""
        if not pii_map:
            return value
        if isinstance(value, str):
            out = value
            for label, raws in pii_map.items():
                if label in out and raws:
                    for raw in raws:
                        if label not in out:
                            break
                        out = out.replace(label, raw, 1)
            return out
        if isinstance(value, dict):
            return {k: self.restore_placeholders(v, pii_map) for k, v in value.items()}
        if isinstance(value, list):
            return [self.restore_placeholders(v, pii_map) for v in value]
        if isinstance(value, tuple):
            return tuple(self.restore_placeholders(v, pii_map) for v in value)
        return value

    @staticmethod
    def _card_replacement(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        # Only treat 13-19 digit runs as cards when they pass Luhn or are grouped like a card.
        grouped = bool(re.search(r"[ \-]", raw.strip()))
        if 13 <= len(digits) <= 19 and (grouped or _luhn_ok(digits)):
            return "[REDACTED_CARD]"
        return raw

    @staticmethod
    def _token_replacement(match: re.Match[str]) -> str:
        raw = match.group(0)
        if raw.lower().startswith("bearer"):
            return raw[: raw.lower().index("bearer") + len("bearer")] + " [REDACTED_TOKEN]"
        return "[REDACTED_TOKEN]"

    def scrub_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.scrub(value)
        if isinstance(value, dict):
            return {k: self.scrub_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.scrub_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.scrub_value(v) for v in value)
        return value

    def contains_pii(self, text: str) -> bool:
        return self.scrub(text) != text


def _classify(exc: Exception) -> ToolError:
    if isinstance(exc, TimeoutError):
        return ToolError(
            code="tool_timeout",
            safe_message="The tool timed out. Please try again.",
            retryable=True,
        )
    if isinstance(exc, ValueError | KeyError | TypeError):
        return ToolError(
            code="invalid_arguments",
            safe_message="The tool rejected the provided arguments.",
            retryable=False,
        )
    return ToolError(
        code="tool_exception",
        safe_message="The tool could not complete the request.",
        retryable=True,
    )


def safe_execute_tool(
    tool_name: str,
    fn: Callable[[], Any],
    *,
    scrubber: PIIScrubber | None = None,
) -> ToolResult:
    """Run a tool, scrub its output, and convert any exception into a safe ToolError."""
    scrubber = scrubber or PIIScrubber()
    try:
        raw = fn()
    except Exception as exc:  # noqa: BLE001 - boundary isolation is the point
        return ToolResult.failure(tool_name, _classify(exc))
    if isinstance(raw, str):
        output = raw
    else:
        output = json.dumps(raw, sort_keys=True, default=str)
    return ToolResult.success(tool_name, scrubber.scrub(output))
