"""Report structured Claude SDK failures in public CI logs."""

import json
import os
from pathlib import Path

transcript = Path(os.environ["RUNNER_TEMP"]) / "claude-execution-output.json"
try:
    messages = json.loads(transcript.read_bytes())
except (OSError, ValueError):
    messages = []

known_errors = (
    "authentication_failed", "oauth_org_not_allowed", "account_on_hold",
    "billing_error", "rate_limit", "overloaded", "invalid_request",
    "model_not_found", "server_error", "max_output_tokens", "cloud_credential_error",
)
category = status = "unavailable"
for message in messages if isinstance(messages, list) else []:
    if not isinstance(message, dict):
        continue
    if message.get("type") == "assistant" and message.get("error") in known_errors:
        category = message["error"]
    if message.get("type") == "result":
        code = message.get("api_error_status")
        if type(code) is int and 400 <= code <= 599:
            status = code
print(f"Claude review failure category: {category}. HTTP status: {status}.")
