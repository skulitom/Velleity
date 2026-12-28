"""Keep what we spend on the Claude API under a limit."""

from __future__ import annotations

import threading

# US dollars per million tokens: input, cache write, cache read, output.
# From https://platform.claude.com/docs/en/about-claude/pricing on 28 December 2026.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
    "claude-sonnet-5-6": (2.00, 2.50, 0.10, 10.00),
    "claude-opus-5-6": (4.00, 5.00, 0.20, 20.00),
}
# Haiku charges more for the whole request once its input passes this many tokens.
LONG_PROMPTS = {"claude-haiku-5-5": (100_000, (0.50, 0.625, 0.05, 2.50))}


class Budget:
    """Adds up what has been spent and refuses a request that could go over the limit.

    Call `hold` before a request to set aside the most it can cost, and `settle` once the real cost is
    known. That way requests sent at the same time can't pass the limit together.
    """

    def __init__(self, limit: float, model: str):
        if model not in PRICES:
            raise ValueError(f"no price on file for {model}, so the limit can't be kept. Add it to PRICES.")
        self.limit = limit
        self.model = model
        self.spent = 0.0
        self.held = 0.0
        self._lock = threading.Lock()

    def _cost(self, fresh: int, written: int, read: int, output: int) -> float:
        prices = PRICES[self.model]
        if self.model in LONG_PROMPTS:
            length, long_prices = LONG_PROMPTS[self.model]
            if fresh + written + read > length:
                prices = long_prices
        return sum(tokens * price for tokens, price in zip((fresh, written, read, output), prices)) / 1e6

    def hold(self, input_tokens: int, output_tokens: int) -> float | None:
        """Set aside the most a request can cost, or return None if that could pass the limit."""
        worst = self._cost(0, input_tokens, 0, output_tokens)
        with self._lock:
            if self.spent + self.held + worst > self.limit:
                return None
            self.held += worst
        return worst

    def settle(self, held: float, usage) -> int:
        """Swap what was set aside for the real cost. Returns how long the conversation is now, in tokens."""
        written = usage.cache_creation_input_tokens or 0
        read = usage.cache_read_input_tokens or 0
        with self._lock:
            self.held -= held
            self.spent += self._cost(usage.input_tokens, written, read, usage.output_tokens)
        return usage.input_tokens + written + read + usage.output_tokens
