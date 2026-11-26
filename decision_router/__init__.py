"""Decision-1.1 powered `auto` model router for the LiteLLM proxy.

Modules:
- config:          YAML config -> typed settings (tiers, prices, thresholds)
- context:         request normalisation, harness filtering, compact routing state
- decision_client: async client for the Foundry `systemone` decision API
- health:          per-model load / error tracking + LiteLLM cooldown awareness
- session:         TTL session store (current model per conversation)
- policy:          pure decision fusion (tiers, multi-turn, cache economics)
- hook:            LiteLLM CustomLogger that rewrites `model: auto`
"""
