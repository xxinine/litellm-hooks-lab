"""Typed configuration for the Decision auto router."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PREFERENCES = ("quality", "balanced", "economy", "speed")
EFFORT_LEVELS = ("minimal", "low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens."""

    input: float
    cached_input: float
    output: float


@dataclass(frozen=True)
class TierConfig:
    name: str
    description: str
    models: tuple[str, ...]
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class DecisionApiConfig:
    endpoint: str
    deployment: str
    api_key_env: str | None = None
    token_scope: str = "https://cognitiveservices.azure.com/.default"
    timeout_seconds: float = 4.0
    connect_timeout_seconds: float = 2.0
    max_attempts: int = 2
    circuit_breaker_failures: int = 3
    circuit_breaker_cooldown_seconds: float = 60.0
    keepwarm_interval_seconds: float = 60.0
    keepwarm_active_window_seconds: float = 1800.0


@dataclass(frozen=True)
class PreferenceConfig:
    # Smallest tier whose cumulative probability reaches this value is chosen.
    cumulative_threshold: float
    # Shift the reasoning effort of the selected tier (-1 lower, +1 higher).
    effort_shift: int = 0
    # Within a tier, prefer the candidate with the lowest observed latency.
    prefer_low_latency: bool = False


@dataclass(frozen=True)
class SwitchingConfig:
    # Continuations never downgrade; upgrades need this probability mass above the current tier.
    upgrade_min_probability: float = 0.5
    # Probability that the user started a new task needed before a downgrade is considered.
    new_task_min_probability: float = 0.6
    # Escalation (user says the last attempt failed / asks for deeper work) bumps one tier.
    escalate_min_probability: float = 0.6
    # Downgrade only when the estimated saving (incl. losing the prompt cache) is at least this ratio.
    downgrade_min_saving_ratio: float = 0.25
    # Assumed upstream requests per user turn (agent tool loop) and output tokens per request.
    requests_per_turn_estimate: int = 6
    output_tokens_per_request_estimate: int = 600


@dataclass(frozen=True)
class StateConfig:
    max_state_chars: int = 6000
    max_previous_user_turns: int = 4
    previous_user_turn_chars: int = 400
    last_assistant_chars: int = 500
    current_request_chars: int = 2600
    # Context-window safety margin when filtering candidates by size.
    context_window_margin: float = 0.85


@dataclass(frozen=True)
class RouterConfig:
    decision: DecisionApiConfig
    tiers: tuple[TierConfig, ...]
    default_tier: str
    prices: dict[str, ModelPrice]
    context_windows: dict[str, int]
    preferences: dict[str, PreferenceConfig]
    default_preference: str
    alias_preferences: dict[str, str]
    client_effort_preferences: dict[str, str]
    control_reasoning_effort: bool
    switching: SwitchingConfig
    state: StateConfig
    session_ttl_seconds: int = 6 * 3600
    max_sessions: int = 5000
    decision_cache_ttl_seconds: int = 900
    continuation_phrases: tuple[str, ...] = ()
    log_path: str | None = None
    log_state_preview: bool = False
    health_window_seconds: float = 120.0
    health_max_failure_ratio: float = 0.5
    health_min_events: int = 3

    @property
    def tier_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tiers)

    def tier_index(self, name: str) -> int:
        return self.tier_names.index(name)

    def tier_by_name(self, name: str) -> TierConfig:
        return self.tiers[self.tier_index(name)]

    def tier_of_model(self, model: str) -> str | None:
        for tier in self.tiers:
            if model in tier.models:
                return tier.name
        return None

    @property
    def alias_models(self) -> tuple[str, ...]:
        return tuple(self.alias_preferences)


def _resolve_env(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("os.environ/"):
        return os.environ.get(value.split("/", 1)[1], "")
    return value


def _litellm_price(model: str) -> ModelPrice | None:
    try:
        import litellm

        info = litellm.model_cost.get(f"azure/{model}") or litellm.model_cost.get(model)
    except Exception:  # noqa: BLE001 - price lookup is best effort
        return None
    if not info or info.get("input_cost_per_token") is None:
        return None
    inp = float(info["input_cost_per_token"]) * 1e6
    cached = info.get("cache_read_input_token_cost")
    return ModelPrice(
        input=inp,
        cached_input=float(cached) * 1e6 if cached is not None else inp * 0.1,
        output=float(info.get("output_cost_per_token") or 0) * 1e6,
    )


def _litellm_context_window(model: str) -> int | None:
    try:
        import litellm

        info = litellm.model_cost.get(f"azure/{model}") or litellm.model_cost.get(model)
    except Exception:  # noqa: BLE001
        return None
    if not info:
        return None
    value = info.get("max_input_tokens")
    return int(value) if value else None


def load_config(path: str | os.PathLike[str] | None = None, raw: dict | None = None) -> RouterConfig:
    """Load config from YAML (or a dict, for tests)."""
    if raw is None:
        if path is None:
            path = os.environ.get("DECISION_ROUTER_CONFIG") or Path(__file__).resolve().parent.parent / "decision_router.yaml"
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    raw = dict(raw)

    d = raw.get("decision") or {}
    decision = DecisionApiConfig(
        endpoint=str(_resolve_env(d.get("endpoint", "os.environ/AZURE_OPENAI_BASE"))).rstrip("/"),
        deployment=str(d.get("deployment", "Decision-1.1")),
        api_key_env=d.get("api_key_env"),
        token_scope=d.get("token_scope", DecisionApiConfig.token_scope),
        timeout_seconds=float(d.get("timeout_seconds", DecisionApiConfig.timeout_seconds)),
        connect_timeout_seconds=float(d.get("connect_timeout_seconds", DecisionApiConfig.connect_timeout_seconds)),
        max_attempts=int(d.get("max_attempts", DecisionApiConfig.max_attempts)),
        circuit_breaker_failures=int(d.get("circuit_breaker_failures", DecisionApiConfig.circuit_breaker_failures)),
        circuit_breaker_cooldown_seconds=float(
            d.get("circuit_breaker_cooldown_seconds", DecisionApiConfig.circuit_breaker_cooldown_seconds)
        ),
        keepwarm_interval_seconds=float(d.get("keepwarm_interval_seconds", DecisionApiConfig.keepwarm_interval_seconds)),
        keepwarm_active_window_seconds=float(
            d.get("keepwarm_active_window_seconds", DecisionApiConfig.keepwarm_active_window_seconds)
        ),
    )

    tiers: list[TierConfig] = []
    for t in raw.get("tiers") or []:
        models = t.get("models") or []
        if isinstance(models, str):
            models = [models]
        effort = t.get("reasoning_effort")
        if effort is not None and effort not in EFFORT_LEVELS:
            raise ValueError(f"tier {t.get('name')}: unknown reasoning_effort {effort!r}")
        tiers.append(
            TierConfig(
                name=str(t["name"]),
                description=" ".join(str(t.get("description", t["name"])).split()),
                models=tuple(str(m) for m in models),
                reasoning_effort=effort,
            )
        )
    if len(tiers) < 2:
        raise ValueError("decision router needs at least two tiers (ordered cheapest -> strongest)")
    names = [t.name for t in tiers]
    if len(set(names)) != len(names):
        raise ValueError("tier names must be unique")
    for t in tiers:
        if not t.models:
            raise ValueError(f"tier {t.name} has no models")

    default_tier = str(raw.get("default_tier", names[min(1, len(names) - 1)]))
    if default_tier not in names:
        raise ValueError(f"default_tier {default_tier!r} is not a tier")

    all_models = {m for t in tiers for m in t.models}
    prices: dict[str, ModelPrice] = {}
    for model, p in (raw.get("prices") or {}).items():
        prices[str(model)] = ModelPrice(
            input=float(p["input"]),
            cached_input=float(p.get("cached_input", float(p["input"]) * 0.1)),
            output=float(p["output"]),
        )
    for model in all_models:
        if model not in prices:
            looked_up = _litellm_price(model)
            if looked_up is not None:
                prices[model] = looked_up

    context_windows: dict[str, int] = {str(k): int(v) for k, v in (raw.get("context_windows") or {}).items()}
    for model in all_models:
        if model not in context_windows:
            looked_up_window = _litellm_context_window(model)
            if looked_up_window:
                context_windows[model] = looked_up_window

    default_prefs = {
        "quality": {"cumulative_threshold": 0.9, "effort_shift": 1},
        "balanced": {"cumulative_threshold": 0.7, "effort_shift": 0},
        "economy": {"cumulative_threshold": 0.5, "effort_shift": 0},
        "speed": {"cumulative_threshold": 0.55, "effort_shift": -1, "prefer_low_latency": True},
    }
    pref_raw = {**default_prefs, **(raw.get("preferences") or {})}
    preferences = {}
    for name, p in pref_raw.items():
        if name not in PREFERENCES:
            raise ValueError(f"unknown preference {name!r}; expected one of {PREFERENCES}")
        threshold = float(p.get("cumulative_threshold", 0.7))
        if not 0 < threshold <= 1:
            raise ValueError(f"preference {name}: cumulative_threshold must be in (0, 1]")
        preferences[name] = PreferenceConfig(
            cumulative_threshold=threshold,
            effort_shift=int(p.get("effort_shift", 0)),
            prefer_low_latency=bool(p.get("prefer_low_latency", False)),
        )
    default_preference = str(raw.get("default_preference", "balanced"))
    if default_preference not in PREFERENCES:
        raise ValueError(f"default_preference must be one of {PREFERENCES}")

    alias_preferences = {str(k): str(v) for k, v in (raw.get("aliases") or {"auto": "default"}).items()}
    for alias, pref in alias_preferences.items():
        if pref != "default" and pref not in PREFERENCES:
            raise ValueError(f"alias {alias}: unknown preference {pref!r}")
    client_effort_preferences = {
        str(k): str(v)
        for k, v in (
            raw.get("client_effort_preferences")
            or {"minimal": "economy", "low": "economy", "medium": "balanced", "high": "quality", "xhigh": "quality"}
        ).items()
    }

    sw = raw.get("switching") or {}
    switching = SwitchingConfig(**{k: type(getattr(SwitchingConfig, k))(v) for k, v in sw.items()})
    st = raw.get("state") or {}
    state = StateConfig(**{k: type(getattr(StateConfig, k))(v) for k, v in st.items()})

    log_path = raw.get("log_path", "logs/decision_router.jsonl")
    if log_path and not os.path.isabs(log_path):
        base = Path(path).resolve().parent if path else Path.cwd()
        log_path = str(base / log_path)

    return RouterConfig(
        decision=decision,
        tiers=tuple(tiers),
        default_tier=default_tier,
        prices=prices,
        context_windows=context_windows,
        preferences=preferences,
        default_preference=default_preference,
        alias_preferences=alias_preferences,
        client_effort_preferences=client_effort_preferences,
        control_reasoning_effort=bool(raw.get("control_reasoning_effort", True)),
        switching=switching,
        state=state,
        session_ttl_seconds=int(raw.get("session_ttl_seconds", 6 * 3600)),
        max_sessions=int(raw.get("max_sessions", 5000)),
        decision_cache_ttl_seconds=int(raw.get("decision_cache_ttl_seconds", 900)),
        continuation_phrases=tuple(str(p).strip().lower() for p in raw.get("continuation_phrases") or ()),
        log_path=log_path or None,
        log_state_preview=bool(raw.get("log_state_preview", False)),
        health_window_seconds=float(raw.get("health_window_seconds", 120.0)),
        health_max_failure_ratio=float(raw.get("health_max_failure_ratio", 0.5)),
        health_min_events=int(raw.get("health_min_events", 3)),
    )
