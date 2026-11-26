"""LiteLLM proxy hook: turns `model: auto` into a concrete model group using Microsoft-Decision-1.1."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import sys
import time
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

from .config import RouterConfig, load_config
from .context import ConversationView, build_state, build_view, request_headers, session_key, text_hash
from .decision_client import DecisionClient, DecisionError, DecisionSignals
from .health import HealthTracker, unavailable_model_groups
from .policy import RouteResult, RoutingInputs, decide_route
from .session import SessionState, TTLStore

logger = logging.getLogger("decision_router")

META_KEY = "decision_router"
PREFERENCE_HEADER = "x-auto-router-preference"
TIER_HEADER = "x-auto-router-tier"
_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _metadata(data: dict) -> dict:
    for key in ("litellm_metadata", "metadata"):
        if isinstance(data.get(key), dict):
            return data[key]
    data["metadata"] = {}
    return data["metadata"]


def _client_effort(data: dict) -> str | None:
    reasoning = data.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort"):
        return str(reasoning["effort"])
    if data.get("reasoning_effort"):
        effort = data["reasoning_effort"]
        return str(effort.get("effort") if isinstance(effort, dict) else effort)
    return None


class DecisionRouterHook(CustomLogger):
    def __init__(self, config: RouterConfig | None = None, decision_client: Any = None, router: Any = None) -> None:
        super().__init__()
        self.cfg = config or load_config()
        self.client = decision_client or DecisionClient(self.cfg.decision, self.cfg.tiers)
        self._router = router
        self.sessions: TTLStore[SessionState] = TTLStore(self.cfg.session_ttl_seconds, self.cfg.max_sessions)
        self.decision_cache: TTLStore[DecisionSignals] = TTLStore(self.cfg.decision_cache_ttl_seconds, 2000)
        self.health = HealthTracker(
            self.cfg.health_window_seconds, self.cfg.health_max_failure_ratio, self.cfg.health_min_events
        )
        self._warmed = False
        self._all_models = {m for t in self.cfg.tiers for m in t.models}

    # ------------------------------------------------------------------ helpers

    @property
    def router(self) -> Any:
        if self._router is not None:
            return self._router
        # Only look at the proxy's router when running inside the proxy; never import it from here.
        proxy_server = sys.modules.get("litellm.proxy.proxy_server")
        return getattr(proxy_server, "llm_router", None) if proxy_server is not None else None

    def _resolve_preference(self, alias: str, data: dict, headers: dict[str, str]) -> tuple[str, str]:
        header_pref = headers.get(PREFERENCE_HEADER, "").strip().lower()
        if header_pref in self.cfg.preferences:
            return header_pref, "header"
        alias_pref = self.cfg.alias_preferences.get(alias, "default")
        if alias_pref != "default":
            return alias_pref, "alias"
        for key in ("metadata", "litellm_metadata"):
            meta = data.get(key)
            if isinstance(meta, dict) and str(meta.get("auto_router_preference", "")).lower() in self.cfg.preferences:
                return str(meta["auto_router_preference"]).lower(), "metadata"
        effort = _client_effort(data)
        if effort and effort in self.cfg.client_effort_preferences:
            pref = self.cfg.client_effort_preferences[effort]
            if pref in self.cfg.preferences:
                return pref, f"client_effort:{effort}"
        return self.cfg.default_preference, "default"

    def _infer_previous_model(self, data: dict) -> str | None:
        """After a proxy restart, recover the previous model from LiteLLM-encoded reasoning item ids."""
        items = data.get("input")
        router = self.router
        if not isinstance(items, list) or router is None:
            return None
        try:
            from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
                EncryptedContentAffinityCheck,
            )

            model_id = EncryptedContentAffinityCheck._extract_model_id_from_input(list(reversed(items)))
            if not model_id:
                return None
            deployment = router.get_deployment(model_id=model_id)
            name = getattr(deployment, "model_name", None)
            return name if name in self._all_models else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _boundary(params: Any) -> tuple | None:
        """Encryption boundary of a deployment: reasoning encrypted by one Foundry resource cannot be
        decrypted by another (verified: 400 "Encrypted content could not be decrypted")."""
        get = params.get if isinstance(params, dict) else (lambda key: getattr(params, key, None))
        base = get("api_base")
        return (str(base).rstrip("/"), get("api_key")) if base else None

    def _group_boundaries(self, model_group: str) -> set[tuple]:
        router = self.router
        if router is None:
            return set()
        try:
            deployments = router.get_model_list(model_name=model_group) or []
        except Exception:  # noqa: BLE001
            return set()
        return {b for d in deployments if (b := self._boundary(d.get("litellm_params") or {})) is not None}

    def _strip_foreign_encrypted_items(self, data: dict, target: str, previous_model: str | None) -> int:
        """Drop reasoning items that the target model's resource cannot decrypt.

        Items carry their origin deployment in LiteLLM-encoded ids; an item whose origin is on another
        resource is removed whole (like encrypted_content_failover does). Items without a decodable
        origin are removed only when the conversation is moving from a model on another resource.
        Messages, tool calls and tool outputs are always kept.
        """
        items = data.get("input")
        router = self.router
        if not isinstance(items, list) or router is None:
            return 0
        targets = self._group_boundaries(target)
        if not targets:
            return 0
        previous_foreign = False
        if previous_model and previous_model != target:
            previous = self._group_boundaries(previous_model)
            previous_foreign = bool(previous) and not (previous & targets)
        try:
            from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
                EncryptedContentAffinityCheck,
            )
        except Exception:  # noqa: BLE001
            return 0
        kept: list = []
        for item in items:
            encrypted = isinstance(item, dict) and (
                item.get("type") == "reasoning"
                or "encrypted_content" in item
                or str(item.get("id", "")).startswith("encitem_")
            )
            if encrypted:
                origin_id = EncryptedContentAffinityCheck._extract_model_id_from_input([item])
                if origin_id:
                    deployment = router.get_deployment(model_id=origin_id)
                    boundary = self._boundary(deployment.litellm_params) if deployment is not None else None
                    foreign = boundary is not None and boundary not in targets
                else:
                    foreign = previous_foreign
                if foreign:
                    continue
            kept.append(item)
        removed = len(items) - len(kept)
        if removed:
            data["input"] = kept
        return removed

    def _is_ack(self, view: ConversationView) -> bool:
        current = view.current_request
        if current is None or current.images:
            return False
        normalized = current.text.strip().lower().rstrip("。.!！~ ")
        return bool(normalized) and normalized in self.cfg.continuation_phrases

    async def _signals(self, view: ConversationView, with_history: bool) -> DecisionSignals:
        state = build_state(view, self.cfg.state)
        key = text_hash(json.dumps(state, ensure_ascii=False, sort_keys=True)) + (":h" if with_history else "")
        cached = self.decision_cache.get(key)
        if cached is not None:
            return dataclasses.replace(cached, latency_ms=0.0, cached=True)
        signals = await self.client.decide(state, with_history)
        self.decision_cache.put(key, signals)
        return signals

    def _apply_effort(self, data: dict, view: ConversationView, effort: str | None) -> None:
        if not self.cfg.control_reasoning_effort or effort is None:
            return
        if view.client == "responses":
            reasoning = data.get("reasoning") if isinstance(data.get("reasoning"), dict) else {}
            data["reasoning"] = {**reasoning, "effort": effort}
        elif view.client == "chat":
            data["reasoning_effort"] = effort

    def _log(self, record: dict) -> None:
        if not self.cfg.log_path:
            return
        try:
            os.makedirs(os.path.dirname(self.cfg.log_path), exist_ok=True)
            with open(self.cfg.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.debug("decision router log write failed: %s", exc)

    # ------------------------------------------------------------------ main hook

    async def route(self, data: dict, user_key: str | None = None) -> RouteResult | None:
        alias = data.get("model")
        if not isinstance(alias, str) or alias not in self.cfg.alias_preferences:
            return None
        if not self._warmed:
            self._warmed = True
            asyncio.create_task(self.client.warmup())

        started = time.perf_counter()
        view = build_view(data)
        headers = request_headers(data)
        preference, preference_source = self._resolve_preference(alias, data, headers)
        pinned = headers.get(TIER_HEADER, "").strip().lower() or None
        if pinned not in self.cfg.tier_names:
            pinned = None

        # The alias is part of the key: switching auto -> auto-quality is a new routing preference.
        skey = session_key(data, view, f"{user_key or ''}|{alias}")
        session = self.sessions.get(skey)
        recovered = False
        if session is None:
            previous = self._infer_previous_model(data)
            if previous is not None:
                session = SessionState(model=previous, tier=self.cfg.tier_of_model(previous) or self.cfg.default_tier)
                recovered = True

        current = view.current_request
        user_hash = text_hash(current.text) if current is not None else None
        user_turn_count = len(view.user_turns)

        skip: str | None = None
        if pinned:
            skip = "pinned"
        elif session is not None and not view.is_new_user_turn:
            skip = "tool_continuation"
        elif session is not None and session.last_user_hash == user_hash and session.user_turns_routed == user_turn_count:
            skip = "same_turn_retry"
        elif session is not None and self._is_ack(view):
            skip = "ack"
        elif current is None:
            skip = "no_user_text"
        elif self.client.circuit_open:
            skip = "circuit_open"

        signals: DecisionSignals | None = None
        decision_error: str | None = None
        if skip is None:
            try:
                signals = await self._signals(view, with_history=user_turn_count > 1 or session is not None)
            except DecisionError as exc:
                decision_error = str(exc)[:200]
                skip = "decision_error"
            except Exception as exc:  # noqa: BLE001 - routing must never fail the request
                decision_error = f"{type(exc).__name__}: {exc}"[:200]
                skip = "decision_error"

        unavailable = await unavailable_model_groups(self.router, self._all_models)

        def healthy(model: str) -> bool:
            return model not in unavailable and self.health.locally_healthy(model)

        result = decide_route(
            self.cfg,
            RoutingInputs(
                preference=preference,
                view=view,
                session=session,
                signals=signals,
                healthy=healthy,
                skip_reason=skip,
                latency=self.health.latency,
                pinned_tier=pinned,
            ),
        )

        # Persist per-conversation state.
        switched = session is not None and session.model != result.model
        if session is None or view.is_new_user_turn or switched or recovered:
            new_state = SessionState(
                model=result.model,
                tier=result.tier,
                effort=result.effort,
                user_turns_routed=user_turn_count if view.is_new_user_turn or session is None
                else session.user_turns_routed,
                last_user_hash=user_hash if view.is_new_user_turn or session is None else session.last_user_hash,
                switches=(session.switches + 1) if switched and session is not None else (session.switches if session else 0),
                last_reason=result.reason,
            )
            self.sessions.put(skey, new_state)
        else:
            session.updated = time.time()
            self.sessions.put(skey, session)

        # Rewrite the request.
        data["model"] = result.model
        self._apply_effort(data, view, result.effort)
        stripped = self._strip_foreign_encrypted_items(data, result.model, session.model if session else None)
        if stripped:
            result.notes.append(f"removed {stripped} reasoning item(s) encrypted by another resource")
        overhead_ms = (time.perf_counter() - started) * 1000
        info = {
            "alias": alias,
            "model": result.model,
            "tier": result.tier,
            "base_tier": result.base_tier,
            "effort": result.effort,
            "reason": result.reason,
            "preference": preference,
            "preference_source": preference_source,
            "session": skey,
            "switched": switched,
            "previous_model": session.model if session is not None else None,
            "decision_called": signals is not None and skip is None,
            "decision_ms": round(signals.latency_ms, 1) if signals is not None else None,
            "decision_cached": bool(signals is not None and signals.cached),
            "router_overhead_ms": round(overhead_ms, 1),
            "notes": result.notes,
        }
        _metadata(data)[META_KEY] = info

        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **info,
            "client": view.client,
            "new_user_turn": view.is_new_user_turn,
            "user_turns": user_turn_count,
            "context_tokens": view.approx_context_tokens,
            "skip": skip,
            "decision_error": decision_error,
            "recovered_session": recovered,
            "tier_probabilities": {k: round(v, 4) for k, v in signals.tier_probabilities.items()} if signals else None,
            "intent": signals.intent if signals else None,
            "intent_probabilities": {k: round(v, 4) for k, v in signals.intent_probabilities.items()}
            if signals and signals.intent_probabilities else None,
            "escalate": round(signals.escalate, 4) if signals and signals.escalate is not None else None,
        }
        if self.cfg.log_state_preview and current is not None:
            record["request_preview"] = current.text[:200]
        self._log(record)
        logger.info(
            "decision router: %s -> %s (tier=%s effort=%s reason=%s decision=%s overhead=%.0fms)",
            alias, result.model, result.tier, result.effort, result.reason,
            f"{signals.latency_ms:.0f}ms" if signals else skip, overhead_ms,
        )
        return result

    async def async_pre_call_hook(self, user_api_key_dict, cache, data: dict, call_type):  # noqa: ANN001
        alias = data.get("model")
        if not isinstance(alias, str) or alias not in self.cfg.alias_preferences:
            return None
        try:
            await self.route(data, user_key=getattr(user_api_key_dict, "token", None))
        except Exception as exc:  # noqa: BLE001 - never fail the user's request because routing failed
            fallback = self.cfg.tier_by_name(self.cfg.default_tier).models[0]
            logger.exception("decision router failed (%s); falling back to %s", exc, fallback)
            data["model"] = fallback
            _metadata(data)[META_KEY] = {"alias": alias, "model": fallback, "reason": f"router_error:{type(exc).__name__}"}
        return data

    async def async_post_call_response_headers_hook(
        self,
        data: dict,
        user_api_key_dict: Any,
        response: object,
        request_headers: dict[str, str] | None = None,
        litellm_call_info: dict[str, object] | None = None,
    ) -> dict[str, str] | None:
        info = None
        for key in ("litellm_metadata", "metadata"):
            meta = data.get(key)
            if isinstance(meta, dict) and isinstance(meta.get(META_KEY), dict):
                info = meta[META_KEY]
                break
        if not info:
            return None
        headers = {
            "x-auto-router-model": str(info.get("model")),
            "x-auto-router-tier": str(info.get("tier")),
            "x-auto-router-reason": str(info.get("reason")),
        }
        if info.get("decision_ms") is not None:
            headers["x-auto-router-decision-ms"] = "cached" if info.get("decision_cached") else str(info["decision_ms"])
        return headers

    # ------------------------------------------------------------------ load tracking

    @staticmethod
    def _model_group(kwargs: dict) -> str | None:
        slo = kwargs.get("standard_logging_object") or {}
        group = slo.get("model_group") if isinstance(slo, dict) else None
        if group:
            return group
        params = kwargs.get("litellm_params") or {}
        meta = params.get("metadata") or params.get("litellm_metadata") or {}
        return meta.get("model_group") if isinstance(meta, dict) else None

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):  # noqa: ANN001
        group = self._model_group(kwargs)
        if group in self._all_models:
            try:
                latency = (end_time - start_time).total_seconds()
            except Exception:  # noqa: BLE001
                latency = None
            self.health.record(group, True, latency)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):  # noqa: ANN001
        group = self._model_group(kwargs)
        if group not in self._all_models:
            return
        exc = kwargs.get("exception")
        status = getattr(exc, "status_code", None)
        if status is None or status in _RETRYABLE_STATUS or (isinstance(status, int) and status >= 500):
            self.health.record(group, False)
