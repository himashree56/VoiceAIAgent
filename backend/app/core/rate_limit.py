from __future__ import annotations

from collections import deque
from collections.abc import Callable
import threading
import time


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client/session identifier."""

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check_allowed(self, key: str) -> tuple[bool, int]:
        """Record an attempt for `key` if allowed and return `(allowed, retry_after_seconds)`."""
        now = self._clock()
        cutoff = now - self._window_seconds

        with self._lock:
            timestamps = self._buckets.setdefault(key, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - timestamps[0])) + 1)
                return False, retry_after

            timestamps.append(now)
            return True, 0

    def reset(self, key: str | None = None) -> None:
        """Reset rate-limit state for one key or all keys."""
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)
