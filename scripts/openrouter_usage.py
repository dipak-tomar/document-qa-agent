"""Print how much the configured OpenRouter key has spent so far (USD), without printing the key.

Used to measure the cost of an eval run: read the number before and after.
    uv run python scripts/openrouter_usage.py
"""

import json
import urllib.request

from docagent.config import Settings

settings = Settings()
if settings.openrouter_api_key is None:
    raise SystemExit("OPENROUTER_API_KEY is not set")
request = urllib.request.Request(
    "https://openrouter.ai/api/v1/key",
    headers={"Authorization": f"Bearer {settings.openrouter_api_key.get_secret_value()}"},
)
with urllib.request.urlopen(request, timeout=20) as response:
    data = json.load(response)["data"]
print(json.dumps({"usage_usd": data.get("usage"), "limit_usd": data.get("limit")}))
