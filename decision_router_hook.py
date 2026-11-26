"""LiteLLM callback entry point for the Decision-1.1 `auto` model router.

Referenced from config.yaml as `decision_router_hook.decision_router_hook`. LiteLLM loads this file by
path, so make the sibling `decision_router` package importable first.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from decision_router.config import load_config  # noqa: E402
from decision_router.hook import DecisionRouterHook  # noqa: E402

decision_router_hook = DecisionRouterHook(
    load_config(os.environ.get("DECISION_ROUTER_CONFIG") or os.path.join(_HERE, "decision_router.yaml"))
)
decision_router_hook.client.prefetch_token()
