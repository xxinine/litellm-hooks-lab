"""Load awareness: recent failures / latency per model group plus LiteLLM cooldown state."""
from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from typing import Any

logger = logging.getLogger("decision_router")


class HealthTracker:
    def __init__(self, window_seconds: float = 120.0, max_failure_ratio: float = 0.5, min_events: int = 3) -> None:
        self.window = window_seconds
        self.max_failure_ratio = max_failure_ratio
        self.min_events = min_events
        self._events: dict[str, deque[tuple[float, bool]]] = defaultdict(deque)
        self._latency: dict[str, float] = {}

    def record(self, model_group: str, ok: bool, latency_s: float | None = None) -> None:
        now = time.time()
        events = self._events[model_group]
        events.append((now, ok))
        self._trim(events, now)
        if ok and latency_s is not None and latency_s > 0:
            previous = self._latency.get(model_group)
            self._latency[model_group] = latency_s if previous is None else 0.8 * previous + 0.2 * latency_s

    def _trim(self, events: deque, now: float) -> None:
        while events and now - events[0][0] > self.window:
            events.popleft()
        while len(events) > 200:
            events.popleft()

    def failure_ratio(self, model_group: str) -> tuple[float, int]:
        events = self._events.get(model_group)
        if not events:
            return 0.0, 0
        self._trim(events, time.time())
        if not events:
            return 0.0, 0
        failures = sum(1 for _, ok in events if not ok)
        return failures / len(events), len(events)

    def latency(self, model_group: str) -> float | None:
        return self._latency.get(model_group)

    def locally_healthy(self, model_group: str) -> bool:
        ratio, n = self.failure_ratio(model_group)
        return not (n >= self.min_events and ratio >= self.max_failure_ratio)


async def unavailable_model_groups(router: Any, model_groups: set[str]) -> set[str]:
    """Model groups that do not exist in the router or whose deployments are all cooling down."""
    if router is None:
        return set()
    try:
        known = set(router.get_model_names())
    except Exception:  # noqa: BLE001
        known = set(model_groups)
    unavailable = {m for m in model_groups if m not in known}
    try:
        from litellm.router_utils.cooldown_handlers import _async_get_cooldown_deployments

        cooling = set(await _async_get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None))
    except Exception as exc:  # noqa: BLE001 - cooldown lookup is best effort
        logger.debug("cooldown lookup failed: %s", exc)
        cooling = set()
    if not cooling:
        return unavailable
    for group in model_groups - unavailable:
        try:
            ids = {
                (d.get("model_info") or {}).get("id")
                for d in router.get_model_list(model_name=group) or []
            }
        except Exception:  # noqa: BLE001
            continue
        ids.discard(None)
        if ids and ids <= cooling:
            unavailable.add(group)
    return unavailable
