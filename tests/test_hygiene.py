import pytest

from agentgate.hygiene import PIIScrubber, safe_execute_tool


@pytest.fixture
def scrubber() -> PIIScrubber:
    return PIIScrubber()


def test_redacts_email(scrubber):
    out = scrubber.scrub("Contact jane.doe+alerts@example.com please")
    assert "jane.doe" not in out and "[REDACTED_EMAIL]" in out


@pytest.mark.parametrize(
    "phone",
    ["415-555-0132", "(415) 555-0132", "+1 415 555 0132", "415.555.0132", "4155550132"],
)
def test_redacts_phone_numbers(scrubber, phone):
    out = scrubber.scrub(f"Call me at {phone} tomorrow")
    assert "0132" not in out and "[REDACTED_PHONE]" in out


def test_redacts_ssn(scrubber):
    out = scrubber.scrub("SSN 123-45-6789 on file")
    assert "6789" not in out and "[REDACTED_SSN]" in out


@pytest.mark.parametrize(
    "card",
    ["4111 1111 1111 1111", "4111-1111-1111-1111", "4111111111111111", "3782 822463 10005"],
)
def test_redacts_payment_cards(scrubber, card):
    out = scrubber.scrub(f"Card {card} expires soon")
    assert "1111 1111" not in out and card not in out
    assert "[REDACTED_CARD]" in out


def test_redacts_bearer_and_api_tokens(scrubber):
    text = (
        "Authorization: Bearer abcdef1234567890XYZ and key sk-proj-ABCDEFGHIJKLMNOP1234 "
        "and AKIAIOSFODNN7EXAMPLE"
    )
    out = scrubber.scrub(text)
    for secret in ("abcdef1234567890XYZ", "sk-proj-ABCDEFGHIJKLMNOP1234", "AKIAIOSFODNN7EXAMPLE"):
        assert secret not in out
    assert "[REDACTED_TOKEN]" in out


def test_leaves_ordinary_text_and_small_numbers_alone(scrubber):
    text = "Your balance is $1,240.50 across 3 accounts, updated 2026-12-19."
    assert scrubber.scrub(text) == text


def test_scrub_is_idempotent(scrubber):
    once = scrubber.scrub("email a@example.com phone 415-555-0132")
    assert scrubber.scrub(once) == once


def test_scrub_handles_none_and_empty(scrubber):
    assert scrubber.scrub("") == ""


def test_scrub_value_recurses_into_structures(scrubber):
    data = {"email": "a@example.com", "items": ["ssn 123-45-6789", 42], "n": 1}
    out = scrubber.scrub_value(data)
    assert out["email"] == "[REDACTED_EMAIL]"
    assert out["items"][0] == "ssn [REDACTED_SSN]"
    assert out["items"][1] == 42


def test_contains_pii(scrubber):
    assert scrubber.contains_pii("reach me at a@example.com")
    assert not scrubber.contains_pii("no personal data here")


def test_safe_execute_tool_returns_output(scrubber):
    result = safe_execute_tool("echo", lambda: "hello", scrubber=scrubber)
    assert result.ok and result.output == "hello"


def test_safe_execute_tool_scrubs_output(scrubber):
    result = safe_execute_tool("echo", lambda: "email a@example.com", scrubber=scrubber)
    assert result.output == "email [REDACTED_EMAIL]"


def test_safe_execute_tool_isolates_exceptions(scrubber):
    def boom() -> str:
        raise RuntimeError("db password=hunter2 at /srv/internal/db.py line 42")

    result = safe_execute_tool("list_recent_activity", boom, scrubber=scrubber)
    assert not result.ok
    assert result.error is not None
    assert result.error.code == "tool_exception"
    assert result.error.retryable is True
    content = result.to_model_content()
    for leak in ("hunter2", "Traceback", "/srv/internal", "RuntimeError"):
        assert leak not in content


def test_safe_execute_tool_maps_timeout_and_value_errors(scrubber):
    def slow() -> str:
        raise TimeoutError("upstream timed out")

    def bad() -> str:
        raise ValueError("bad account id")

    t = safe_execute_tool("t", slow, scrubber=scrubber)
    v = safe_execute_tool("t", bad, scrubber=scrubber)
    assert t.error is not None and t.error.code == "tool_timeout" and t.error.retryable
    assert v.error is not None and v.error.code == "invalid_arguments" and not v.error.retryable


def test_safe_execute_tool_stringifies_non_string_results(scrubber):
    result = safe_execute_tool("t", lambda: {"balance": 10}, scrubber=scrubber)
    assert result.ok and '"balance": 10' in (result.output or "")
