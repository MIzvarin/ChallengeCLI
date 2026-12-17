"""Per-model circuit breakers shared by workers of the same API process."""

from collections import defaultdict
from math import ceil
from threading import Lock
from time import monotonic


class CircuitBreaker:
    """Issue a generation token so stale attempts cannot close a newer circuit."""

    def __init__(self):
        self._lock = Lock()
        self._generation = 0
        self._failures = 0
        self._until = None
        self._probing = False

    def acquire(self):
        """Return a generation and zero, or no generation and seconds to wait."""
        with self._lock:
            if self._until is not None:
                left = self._until - monotonic()
                if left > 0 or self._probing:
                    return None, max(1, ceil(left))
                self._probing = True
            return self._generation, 0

    def finish(self, generation, failed):
        """None means no provider call took place, for example on budget denial."""
        with self._lock:
            if generation != self._generation:
                return
            probing = self._probing
            self._probing = False
            if failed is None:
                return
            if not failed:
                self._failures = 0
                self._until = None
                return
            self._failures += 1
            if probing or self._failures >= 5:
                self._generation += 1
                self._until = monotonic() + 30


circuits = defaultdict(CircuitBreaker)
