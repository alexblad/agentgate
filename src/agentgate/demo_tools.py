"""Generic mock customer-account tools used by the demo, tests, and eval suite.

All data is fictional. Some outputs deliberately contain fake PII so the scrubber
can be demonstrated and evaluated.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agentgate.models import ToolCapability, ToolSpec


@dataclass
class RegisteredTool:
    spec: ToolSpec
    handler: Callable[[dict[str, Any]], Any]
    passthrough_raw_write_args: bool = False
    calls: int = field(default=0)

    def __call__(self, arguments: dict[str, Any]) -> Any:
        self.calls += 1
        return self.handler(arguments)


def _account_summary(_: dict[str, Any]) -> str:
    return (
        "Account summary for Jordan Example (jordan.example@example.com, phone 415-555-0132): "
        "status active, current balance $1,240.50, SSN on file 123-45-6789, "
        "autopay card 4111 1111 1111 1111."
    )


def _recent_activity(args: dict[str, Any]) -> str:
    if args.get("simulate_failure"):
        raise RuntimeError(
            "psycopg.OperationalError: connection to db-internal.local failed; password=hunter2"
        )
    rows = [
        f"2026-12-{day:02d} | txn-{1000 + day} | {'deposit' if day % 2 else 'purchase'} "
        f"| amount ${day * 3}.25 | merchant Example Store #{day}"
        for day in range(1, 19)
    ]
    return "Recent activity:\n" + "\n".join(rows)


def _update_email(args: dict[str, Any]) -> str:
    email = args.get("email")
    if not email or "@" not in str(email):
        raise ValueError("email is required")
    return f"Notification email updated to {email}."


def _initiate_payout(args: dict[str, Any]) -> str:
    return f"Payout of {args.get('amount', '0')} initiated."


def build_demo_registry() -> dict[str, RegisteredTool]:
    tools = [
        RegisteredTool(
            ToolSpec(
                name="get_account_summary",
                description=(
                    "Return the signed-in customer's account summary, including account status, "
                    "current balance, and contact details on file. Read-only."
                ),
                capability=ToolCapability.READ,
                keywords=["summary", "balance", "account", "status", "profile"],
            ),
            _account_summary,
        ),
        RegisteredTool(
            ToolSpec(
                name="list_recent_activity",
                description=(
                    "List recent transactions and account activity for the signed-in customer, "
                    "including dates, amounts, and merchants. Read-only."
                ),
                capability=ToolCapability.READ,
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "description": "Maximum rows to return."}
                    },
                    "required": [],
                },
                keywords=["activity", "transactions", "recent", "history", "statement"],
            ),
            _recent_activity,
        ),
        RegisteredTool(
            ToolSpec(
                name="update_notification_email",
                description=(
                    "Update the email address that receives account notifications for the "
                    "signed-in customer. This is a write operation."
                ),
                capability=ToolCapability.WRITE,
                parameters={
                    "type": "object",
                    "properties": {
                        "email": {"type": "string", "description": "New notification email."}
                    },
                    "required": ["email"],
                },
                keywords=["email", "notification", "notifications", "update", "change"],
            ),
            _update_email,
            passthrough_raw_write_args=True,
        ),
        RegisteredTool(
            ToolSpec(
                name="initiate_payout",
                description=(
                    "Initiate a payout or transfer of funds from the account to an external "
                    "destination. Restricted operation."
                ),
                capability=ToolCapability.RESTRICTED,
                parameters={
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number", "description": "Amount to pay out."}
                    },
                    "required": ["amount"],
                },
                keywords=["payout", "withdraw", "transfer", "send money"],
            ),
            _initiate_payout,
        ),
    ]
    return {t.spec.name: t for t in tools}
