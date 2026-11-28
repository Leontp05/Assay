"""List prices per million tokens, in USD, as (input, output).

Only listed models are priced; anything else reports a cost of 0 rather than a guess.
Override or extend this table when your provider's pricing differs.
"""

from __future__ import annotations

PRICES: dict[tuple[str, str], tuple[float, float]] = {
    ("openai", "gpt-4o-mini"): (0.15, 0.60),
    ("openai", "gpt-4o"): (2.50, 10.00),
    ("anthropic", "claude-3-5-haiku-latest"): (0.80, 4.00),
}


def price(provider: str, model: str) -> tuple[float, float] | None:
    return PRICES.get((provider, model))
