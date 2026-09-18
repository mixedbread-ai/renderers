"""Bounded, thread-safe caching of immutable image preprocessing results."""

from __future__ import annotations

import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from typing import Any


def _retained_bytes(value: Any) -> int:
    size = sys.getsizeof(value)
    if isinstance(value, Mapping):
        return size + sum(_retained_bytes(k) + _retained_bytes(v) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return size + sum(_retained_bytes(v) for v in value)
    if hasattr(value, "nbytes"):
        return size + int(value.nbytes)
    return size


class ImageCache:
    """LRU with a conservative retained-byte bound and one producer per key.

    Values must not be mutated after publication. In-flight computations and
    values held by callers are not part of the retained-cache memory bound.
    """

    def __init__(self, max_entries: int, max_bytes: int):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("Image-cache limits must be nonnegative")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._values: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._pending: dict[Any, Future] = {}
        self._lock = threading.Lock()
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._compute_seconds = 0.0

    def get_or_compute(self, key: Any, compute: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._values:
                value, _ = self._values[key]
                self._values.move_to_end(key)
                self._hits += 1
                return value
            future = self._pending.get(key)
            owner = future is None
            if owner:
                future = Future()
                self._pending[key] = future
                self._misses += 1
            else:
                self._coalesced += 1
        if not owner:
            return future.result()

        started = time.perf_counter()
        try:
            value = compute()
            size = _retained_bytes(key) + _retained_bytes(value)
        except BaseException as exc:
            # Wake every waiter on failures, including cancellation/interrupts.
            with self._lock:
                self._pending.pop(key)
            future.set_exception(exc)
            raise
        with self._lock:
            self._compute_seconds += time.perf_counter() - started
            if self.max_entries > 0 and 0 < size <= self.max_bytes:
                while self._values and (len(self._values) >= self.max_entries or self._bytes + size > self.max_bytes):
                    _, (_, removed_size) = self._values.popitem(last=False)
                    self._bytes -= removed_size
                self._values[key] = (value, size)
                self._bytes += size
            self._pending.pop(key)
        future.set_result(value)
        return value

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "entries": len(self._values),
                "retained_bytes": self._bytes,
                "hits": self._hits,
                "misses": self._misses,
                "coalesced": self._coalesced,
                "compute_seconds": self._compute_seconds,
            }
