"""Async client for Microsoft-Decision-1.1 (`/providers/microsoft/v1/systemone`)."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import DecisionApiConfig, TierConfig

logger = logging.getLogger("decision_router")

INTENTS = {
    "continue": (
        "Continues or refines the ongoing task: follow-up, correction, answer to the assistant's question, "
        "approval to proceed, or a request that refers back to earlier work (it / that / 继续 / 再改一下)"
    ),
    "new_task": "Starts a different task that does not depend on the earlier conversation",
    "chitchat": "Greeting, thanks, acknowledgement or small talk with no real task",
}


class DecisionError(RuntimeError):
    pass


@dataclass
class DecisionSignals:
    """Parsed answers from the decision model."""

    tier_probabilities: dict[str, float]
    intent_probabilities: dict[str, float] = field(default_factory=dict)
    escalate: float | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    cached: bool = False

    @property
    def tier_choice(self) -> str:
        return max(self.tier_probabilities, key=self.tier_probabilities.__getitem__)

    @property
    def intent(self) -> str | None:
        if not self.intent_probabilities:
            return None
        return max(self.intent_probabilities, key=self.intent_probabilities.__getitem__)


def build_questions(tiers: tuple[TierConfig, ...], with_history: bool) -> dict[str, Any]:
    questions: dict[str, Any] = {
        "tier": {
            "type": "choice",
            "instructions": (
                "Pick the cheapest model tier that can still fully and reliably complete current_user_request. "
                "Interpret the request in the context of the earlier turns (resolve references such as "
                "'it', 'that', 'the same for X', '继续', '方案二'). Judge the work the request actually needs, "
                "not its length."
            ),
            "criteria": {t.name: t.description for t in tiers},
        }
    }
    if with_history:
        questions["intent"] = {
            "type": "choice",
            "instructions": "How does current_user_request relate to the earlier conversation?",
            "criteria": dict(INTENTS),
        }
        questions["escalate"] = {
            "type": "noul",
            "instructions": (
                "Does current_user_request say the previous answer or attempt was wrong, did not work or was "
                "insufficient, or explicitly ask for deeper, more careful or more thorough work?"
            ),
            "criteria": {
                "true": "Reports failure / dissatisfaction or asks for more depth or care",
                "false": "No complaint and no request for extra depth",
            },
        }
    return questions


class _TokenProvider:
    """Caches an Entra ID token and refreshes it ahead of expiry, off the event loop."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        self._token: str | None = None
        self._expires_on = 0.0
        self._lock = asyncio.Lock()
        self._credential = None
        self._refreshing: asyncio.Task | None = None

    def _fetch(self) -> tuple[str, float]:
        if self._credential is None:
            from azure.identity import DefaultAzureCredential

            self._credential = DefaultAzureCredential(exclude_interactive_browser_credential=True)
        token = self._credential.get_token(self.scope)
        return token.token, float(token.expires_on)

    async def _refresh(self) -> None:
        token, expires = await asyncio.to_thread(self._fetch)
        self._token, self._expires_on = token, expires

    def prefetch_in_background(self) -> None:
        """Fetch the first token in a daemon thread at startup (`az` CLI takes 1-2s)."""
        import threading

        def run() -> None:
            try:
                self._token, self._expires_on = self._fetch()
            except Exception as exc:  # noqa: BLE001 - the request path will retry
                logger.warning("decision router: token prefetch failed: %s", exc)

        threading.Thread(target=run, name="decision-token-prefetch", daemon=True).start()

    async def get(self) -> str:
        now = time.time()
        if self._token and now < self._expires_on - 600:
            return self._token
        if self._token and now < self._expires_on - 60:
            # Still valid: refresh in the background so no request waits on `az`.
            if self._refreshing is None or self._refreshing.done():
                self._refreshing = asyncio.create_task(self._refresh())
            return self._token
        async with self._lock:
            if not self._token or time.time() >= self._expires_on - 60:
                await self._refresh()
        assert self._token is not None
        return self._token


class DecisionClient:
    def __init__(self, cfg: DecisionApiConfig, tiers: tuple[TierConfig, ...]) -> None:
        self.cfg = cfg
        self.tiers = tiers
        self.url = f"{cfg.endpoint}/providers/microsoft/v1/systemone"
        self._client: httpx.AsyncClient | None = None
        self._api_key = os.environ.get(cfg.api_key_env) if cfg.api_key_env else None
        self._tokens = None if self._api_key else _TokenProvider(cfg.token_scope)
        self._consecutive_failures = 0
        self._open_until = 0.0
        self._last_used = 0.0
        self._keepwarm_task: asyncio.Task | None = None

    def prefetch_token(self) -> None:
        if self._tokens is not None:
            self._tokens.prefetch_in_background()

    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self._open_until

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.cfg.timeout_seconds, connect=self.cfg.connect_timeout_seconds),
                limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=120),
            )
        return self._client

    async def _headers(self) -> dict[str, str]:
        if self._api_key:
            return {"api-key": self._api_key, "Content-Type": "application/json"}
        assert self._tokens is not None
        return {"Authorization": f"Bearer {await self._tokens.get()}", "Content-Type": "application/json"}

    async def warmup(self) -> None:
        """Fetch a token and open a connection so the first routed request does not pay for it."""
        try:
            await self._headers()
            await self._http().get(self.cfg.endpoint, timeout=5)
        except Exception as exc:  # noqa: BLE001 - warmup is best effort
            logger.debug("decision warmup failed: %s", exc)

    async def _keepwarm_loop(self, interval: float, active_window: float) -> None:
        """A fresh TLS connection to Foundry costs ~1-1.5s; keep the pooled one alive while users are active."""
        while True:
            await asyncio.sleep(interval)
            if time.monotonic() - self._last_used > active_window:
                continue
            try:
                await self._http().get(self.cfg.endpoint, timeout=5)
            except Exception:  # noqa: BLE001 - best effort
                if self._client is not None:
                    await self._client.aclose()
                    self._client = None

    def _ensure_keepwarm(self) -> None:
        if self.cfg.keepwarm_interval_seconds <= 0:
            return
        if self._keepwarm_task is None or self._keepwarm_task.done():
            self._keepwarm_task = asyncio.create_task(
                self._keepwarm_loop(self.cfg.keepwarm_interval_seconds, self.cfg.keepwarm_active_window_seconds)
            )

    def _record(self, ok: bool) -> None:
        if ok:
            self._consecutive_failures = 0
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.cfg.circuit_breaker_failures:
            self._open_until = time.monotonic() + self.cfg.circuit_breaker_cooldown_seconds
            logger.warning(
                "decision router: circuit open for %.0fs after %d failures",
                self.cfg.circuit_breaker_cooldown_seconds,
                self._consecutive_failures,
            )

    async def decide(self, state: dict, with_history: bool) -> DecisionSignals:
        if self.circuit_open:
            raise DecisionError("circuit open")
        self._last_used = time.monotonic()
        self._ensure_keepwarm()
        body = {
            "model": self.cfg.deployment,
            "state": state,
            "questions": build_questions(self.tiers, with_history),
        }
        deadline = time.monotonic() + self.cfg.timeout_seconds
        last_exc: Exception | None = None
        started = time.perf_counter()
        for attempt in range(max(1, self.cfg.max_attempts)):
            remaining = deadline - time.monotonic()
            if remaining <= 0.2:
                break
            try:
                response = await self._http().post(
                    self.url, json=body, headers=await self._headers(), timeout=httpx.Timeout(
                        remaining, connect=min(self.cfg.connect_timeout_seconds, remaining)
                    )
                )
                if response.status_code in (429, 500, 502, 503, 504):
                    last_exc = DecisionError(f"HTTP {response.status_code}")
                    continue
                if response.status_code != 200:
                    self._record(False)
                    raise DecisionError(f"HTTP {response.status_code}: {response.text[:200]}")
                signals = self._parse(response.json())
                signals.latency_ms = (time.perf_counter() - started) * 1000
                self._record(True)
                return signals
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                # TLS resets were observed against Foundry; drop the pool before retrying.
                if self._client is not None:
                    await self._client.aclose()
                    self._client = None
            except DecisionError:
                raise
            except Exception as exc:  # noqa: BLE001 - malformed payloads etc.
                self._record(False)
                raise DecisionError(f"unexpected decision response: {exc}") from exc
        self._record(False)
        raise DecisionError(f"decision call failed: {last_exc!r}")

    def _parse(self, payload: Any) -> DecisionSignals:
        if not isinstance(payload, dict) or not isinstance(payload.get("answers"), dict):
            raise DecisionError("decision response has no answers")
        answers = payload["answers"]
        tier = answers.get("tier") or {}
        probs = tier.get("probabilities")
        names = {t.name for t in self.tiers}
        if not isinstance(probs, dict) or not names.issubset(probs):
            choice = tier.get("choice")
            if choice not in names:
                raise DecisionError(f"decision response has no usable tier answer: {tier!r}")
            probs = {n: (1.0 if n == choice else 0.0) for n in names}
        total = sum(float(probs[n]) for n in names) or 1.0
        tier_probs = {t.name: float(probs[t.name]) / total for t in self.tiers}

        intent_probs: dict[str, float] = {}
        intent = answers.get("intent") or {}
        if isinstance(intent.get("probabilities"), dict):
            raw = intent["probabilities"]
            s = sum(float(v) for v in raw.values()) or 1.0
            intent_probs = {k: float(v) / s for k, v in raw.items()}
        escalate = (answers.get("escalate") or {}).get("noul")
        usage = payload.get("usage") or {}
        return DecisionSignals(
            tier_probabilities=tier_probs,
            intent_probabilities=intent_probs,
            escalate=float(escalate) if escalate is not None else None,
            input_tokens=int(usage.get("input_tokens") or 0),
        )

    async def aclose(self) -> None:
        if self._keepwarm_task is not None:
            self._keepwarm_task.cancel()
        if self._client is not None:
            await self._client.aclose()
