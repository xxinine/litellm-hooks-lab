"""Pure routing policy: Decision signals + session + preference + health -> model.

Order of reasoning:
1. Base tier from the decision model's tier distribution: the cheapest tier whose cumulative
   probability reaches the preference threshold (quality 0.9 ... economy 0.5).
2. Multi-turn adjustment when the conversation already has a model:
   - chitchat            -> stay (switching for "thanks" only burns the prompt cache)
   - continuation        -> never downgrade; upgrade only with enough probability mass above current
   - new task            -> free choice, but a downgrade must pay for the lost prompt cache
   - escalation signal   -> at least one tier above the current one
3. Candidate selection inside the tier: keep the session's model when possible (cache), skip
   unhealthy / cooling-down groups and models whose context window cannot hold the conversation,
   shift to a neighbouring tier (up first) when a whole tier is unavailable.
4. Reasoning effort = tier effort shifted by the preference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import RouterConfig
from .context import ConversationView
from .decision_client import DecisionSignals
from .session import SessionState

_EFFORT_ORDER = ("low", "medium", "high")


@dataclass
class RoutingInputs:
    preference: str
    view: ConversationView
    session: SessionState | None
    signals: DecisionSignals | None
    healthy: Callable[[str], bool]
    skip_reason: str | None = None
    latency: Callable[[str], float | None] = lambda _m: None
    pinned_tier: str | None = None


@dataclass
class RouteResult:
    model: str
    tier: str
    effort: str | None
    reason: str
    base_tier: str | None = None
    notes: list[str] = field(default_factory=list)


def turn_cost(price, context_tokens: int, requests: int, output_tokens: int, warm: bool) -> float:
    """USD for one user turn of `requests` upstream calls re-reading `context_tokens` of prefix."""
    out = requests * output_tokens * price.output
    if warm:
        prefix = requests * context_tokens * price.cached_input
    else:
        prefix = context_tokens * price.input + (requests - 1) * context_tokens * price.cached_input
    return (prefix + out) / 1e6


def downgrade_pays_off(cfg: RouterConfig, current_model: str, new_model: str, context_tokens: int) -> tuple[bool, str]:
    cur, new = cfg.prices.get(current_model), cfg.prices.get(new_model)
    if cur is None or new is None:
        return True, "no-price"
    sw = cfg.switching
    k, o = max(1, sw.requests_per_turn_estimate), sw.output_tokens_per_request_estimate
    stay = turn_cost(cur, context_tokens, k, o, warm=True)
    switch = turn_cost(new, context_tokens, k, o, warm=False)
    ok = switch <= stay * (1 - sw.downgrade_min_saving_ratio)
    return ok, f"stay=${stay:.4f} switch=${switch:.4f}"


def base_tier_index(cfg: RouterConfig, probabilities: dict[str, float], preference: str) -> int:
    threshold = cfg.preferences[preference].cumulative_threshold
    cumulative = 0.0
    for i, name in enumerate(cfg.tier_names):
        cumulative += probabilities.get(name, 0.0)
        if cumulative >= threshold - 1e-9:
            return i
    return len(cfg.tiers) - 1


def shift_effort(effort: str | None, shift: int) -> str | None:
    if effort is None or shift == 0:
        return effort
    if effort not in _EFFORT_ORDER:
        return effort
    i = min(max(_EFFORT_ORDER.index(effort) + shift, 0), len(_EFFORT_ORDER) - 1)
    return _EFFORT_ORDER[i]


def _fits(cfg: RouterConfig, model: str, tokens: int) -> bool:
    window = cfg.context_windows.get(model)
    return window is None or tokens <= window * cfg.state.context_window_margin


def _pick_in_tier(cfg: RouterConfig, tier_index: int, inputs: RoutingInputs) -> str | None:
    tier = cfg.tiers[tier_index]
    models = list(tier.models)
    if cfg.preferences[inputs.preference].prefer_low_latency:
        known = [(inputs.latency(m), i, m) for i, m in enumerate(models)]
        models = [m for _, _, m in sorted(known, key=lambda x: (x[0] is None, x[0] or 0, x[1]))]
    session = inputs.session
    if session is not None and session.model in models:
        models.remove(session.model)
        models.insert(0, session.model)
    tokens = inputs.view.approx_context_tokens
    for model in models:
        if inputs.healthy(model) and _fits(cfg, model, tokens):
            return model
    return None


def _select_model(cfg: RouterConfig, target: int, inputs: RoutingInputs, notes: list[str]) -> tuple[int, str] | None:
    order = [target] + list(range(target + 1, len(cfg.tiers))) + list(range(target - 1, -1, -1))
    for idx in order:
        model = _pick_in_tier(cfg, idx, inputs)
        if model is not None:
            if idx != target:
                notes.append(f"tier {cfg.tier_names[target]} unavailable -> {cfg.tier_names[idx]}")
            return idx, model
    return None


def decide_route(cfg: RouterConfig, inputs: RoutingInputs) -> RouteResult:
    names = cfg.tier_names
    session = inputs.session
    signals = inputs.signals
    notes: list[str] = []
    current = cfg.tier_index(session.tier) if session is not None and session.tier in names else None
    base_name: str | None = None

    if inputs.pinned_tier is not None and inputs.pinned_tier in names:
        target, reason = cfg.tier_index(inputs.pinned_tier), "pinned_by_client"
    elif signals is None:
        if current is not None:
            target, reason = current, f"sticky:{inputs.skip_reason or 'no_decision'}"
        else:
            target, reason = cfg.tier_index(cfg.default_tier), f"default:{inputs.skip_reason or 'no_decision'}"
    else:
        base = base_tier_index(cfg, signals.tier_probabilities, inputs.preference)
        base_name = names[base]
        sw = cfg.switching
        escalate = (signals.escalate or 0.0) >= sw.escalate_min_probability
        if current is None:
            target, reason = base, "decision"
            if escalate and len(inputs.view.user_turns) > 1:
                target, reason = min(base + 1, len(names) - 1), "decision+escalate"
        else:
            intent = signals.intent
            p_new = signals.intent_probabilities.get("new_task", 0.0)
            if intent == "chitchat" and not escalate:
                target, reason = current, "chitchat_stay"
            elif p_new >= sw.new_task_min_probability:
                target, reason = base, "new_task"
                if base < current:
                    pays, detail = downgrade_pays_off(
                        cfg, session.model, cfg.tiers[base].models[0], inputs.view.approx_context_tokens
                    )
                    notes.append(detail)
                    if pays:
                        reason = "new_task_downgrade"
                    else:
                        target, reason = current, "new_task_keep_cache"
            else:
                mass_above = sum(signals.tier_probabilities.get(n, 0.0) for n in names[current + 1 :])
                if base > current and mass_above >= sw.upgrade_min_probability:
                    target, reason = base, "continue_upgrade"
                else:
                    target, reason = current, "continue_stay"
            if escalate and target <= current:
                target, reason = min(current + 1, len(names) - 1), "escalate"

    picked = _select_model(cfg, target, inputs, notes)
    if picked is None:
        fallback_model = session.model if session is not None else cfg.tier_by_name(cfg.default_tier).models[0]
        fallback_tier = cfg.tier_of_model(fallback_model) or cfg.default_tier
        notes.append("no healthy candidate; leaving it to litellm fallbacks")
        idx, model = cfg.tier_index(fallback_tier), fallback_model
        reason += "+no_healthy"
    else:
        idx, model = picked
    tier = cfg.tiers[idx]
    effort = shift_effort(tier.reasoning_effort, cfg.preferences[inputs.preference].effort_shift)
    return RouteResult(model=model, tier=tier.name, effort=effort, reason=reason, base_tier=base_name, notes=notes)
