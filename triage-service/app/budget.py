"""Hard guarantee that at most `share` of tickets go to the LLM.

Token bucket: every ticket adds `share` tokens (capped at `burst`); an LLM call
spends one whole token. Tokens can never go negative, so over any run of N
tickets the number of LLM calls is <= share * N, whatever the traffic looks
like. The cap only limits how many saved-up calls can be spent in a burst.

The routing threshold is tuned so that ~12% of tickets want the LLM; the bucket
is the safety net for days when far more tickets are unusual (e.g. a new
product launch), so cost stays bounded and the rest fall back to humans.
"""
from __future__ import annotations

import threading


class LLMBudget:
    def __init__(self, share: float = 0.25, burst: float = 5.0):
        if not 0.0 <= share <= 1.0:
            raise ValueError("share must be between 0 and 1")
        self.share = share
        self.burst = max(burst, 1.0)
        self._tokens = 0.0
        self._lock = threading.Lock()
        self.tickets = 0
        self.calls = 0

    def register_ticket(self) -> None:
        with self._lock:
            self.tickets += 1
            self._tokens = min(self.burst, self._tokens + self.share)

    def try_acquire(self) -> bool:
        with self._lock:
            if self._tokens >= 1.0 - 1e-9:
                self._tokens -= 1.0
                self.calls += 1
                return True
            return False

    def reset(self) -> None:
        with self._lock:
            self._tokens, self.tickets, self.calls = 0.0, 0, 0

    @property
    def used_share(self) -> float:
        return self.calls / self.tickets if self.tickets else 0.0
