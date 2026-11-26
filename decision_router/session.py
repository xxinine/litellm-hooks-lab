"""In-memory TTL stores for per-conversation routing state and decision results."""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class SessionState:
    model: str
    tier: str
    effort: str | None = None
    user_turns_routed: int = 0
    last_user_hash: str | None = None
    switches: int = 0
    last_reason: str = ""
    updated: float = field(default_factory=time.time)


class TTLStore(Generic[T]):
    """Small LRU + TTL map. Single-process (the proxy runs with --num_workers 1)."""

    def __init__(self, ttl_seconds: float, max_items: int) -> None:
        self.ttl = ttl_seconds
        self.max_items = max_items
        self._data: OrderedDict[str, tuple[float, T]] = OrderedDict()

    def get(self, key: str) -> T | None:
        item = self._data.get(key)
        if item is None:
            return None
        stamp, value = item
        if time.time() - stamp > self.ttl:
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return value

    def put(self, key: str, value: T) -> None:
        self._data[key] = (time.time(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)
