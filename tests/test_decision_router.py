"""Offline tests for the Decision-1.1 auto router (no network).

    .venv/bin/python -m unittest tests/test_decision_router.py -v
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_router.config import load_config  # noqa: E402
from decision_router.context import build_state, build_view, clean_user_text, session_key  # noqa: E402
from decision_router.decision_client import DecisionClient, DecisionError, DecisionSignals  # noqa: E402
from decision_router.hook import DecisionRouterHook  # noqa: E402
from decision_router.policy import RoutingInputs, decide_route, downgrade_pays_off  # noqa: E402
from decision_router.session import SessionState  # noqa: E402

CONFIG_PATH = ROOT / "decision_router.yaml"

# Real payload captured from the Decision-1.1 deployment (2026-11-26).
REAL_PAYLOAD = {
    "model": "microsoft-decision-1.1",
    "answers": {
        "continues": {"type": "noul", "noul": 0.2044348354868725},
        "tier": {
            "type": "choice",
            "choice": "heavy",
            "confidence": 0.9658522014524682,
            "probabilities": {"heavy": 0.9772348009683122, "light": 0.0039427824541360965, "standard": 0.018822416577551754},
        },
    },
    "usage": {"input_tokens": 169, "output_tokens": 3},
}


def cfg(**overrides):
    import yaml

    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["log_path"] = None
    raw.update(overrides)
    return load_config(raw=raw)


def signals(tiers, intent=None, escalate=None):
    names = ["light", "standard", "strong", "frontier"]
    probs = dict(zip(names, tiers))
    intents = {}
    if intent:
        intents = {"continue": 0.02, "new_task": 0.02, "chitchat": 0.02}
        intents[intent] = 0.96
    return DecisionSignals(tier_probabilities=probs, intent_probabilities=intents, escalate=escalate, latency_ms=400)


LIGHT = [0.97, 0.02, 0.01, 0.0]
STANDARD = [0.02, 0.95, 0.02, 0.01]
STRONG = [0.0, 0.03, 0.9, 0.07]
FRONTIER = [0.0, 0.0, 0.05, 0.95]


def codex_input(*, tool_loop=False, user_text="帮我把认证模块迁移到 JWT", history=()):
    items = [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "<app-context>long harness text</app-context>"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>\n<cwd>/repo</cwd>\n</environment_context>"}]},
    ]
    for u, a in history:
        items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": u}]})
        items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": a}]})
    items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": user_text}]})
    if tool_loop:
        items += [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "xxx", "summary": []},
            {"type": "function_call", "name": "shell", "call_id": "c1", "arguments": "{\"cmd\": \"ls\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "Traceback (most recent call last):\nValueError: boom"},
            {"type": "custom_tool_call", "name": "apply_patch", "call_id": "c2", "input": "*** Begin Patch"},
            {"type": "custom_tool_call_output", "call_id": "c2", "output": "Done"},
        ]
    return items


class FakeDecision:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []
        self.circuit_open = False

    async def decide(self, state, with_history):
        self.calls.append((state, with_history))
        if self.error:
            raise self.error
        return self.result

    async def warmup(self):
        return None


class FakeRouter:
    def __init__(self, models, deployments=None):
        self.models = models
        self.deployments = deployments or {}

    def get_model_names(self):
        return list(self.models)

    def get_model_list(self, model_name=None):
        return [{"model_info": {"id": f"id-{model_name}"}}]

    def get_deployment(self, model_id):
        return self.deployments.get(model_id)


# ---------------------------------------------------------------------------


class ConfigTests(unittest.TestCase):
    def test_real_config_loads_with_prices_and_windows(self):
        c = load_config(CONFIG_PATH)
        self.assertEqual(c.tier_names, ("light", "standard", "strong", "frontier"))
        for tier in c.tiers:
            for model in tier.models:
                self.assertIn(model, c.prices, model)
                self.assertIn(model, c.context_windows, model)
        self.assertEqual(c.alias_preferences["auto-fast"], "speed")

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            cfg(tiers=[{"name": "only", "models": ["x"]}])
        with self.assertRaises(ValueError):
            cfg(default_tier="nope")

    def test_config_aliases_are_registered_in_litellm_config(self):
        import yaml

        proxy = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        names = {m["model_name"] for m in proxy["model_list"]}
        c = load_config(CONFIG_PATH)
        for alias in c.alias_preferences:
            self.assertIn(alias, names)
        for tier in c.tiers:
            for model in tier.models:
                self.assertIn(model, names, f"{model} must be a model_name in config.yaml")
        self.assertIn("decision_router_hook.decision_router_hook", proxy["litellm_settings"]["callbacks"])


class ContextTests(unittest.TestCase):
    def test_codex_harness_messages_are_not_user_turns(self):
        view = build_view({"model": "auto", "input": codex_input()})
        self.assertEqual(view.client, "responses")
        self.assertEqual([t.text for t in view.user_turns], ["帮我把认证模块迁移到 JWT"])
        self.assertTrue(view.is_new_user_turn)

    def test_tool_loop_is_not_a_new_user_turn(self):
        view = build_view({"model": "auto", "input": codex_input(tool_loop=True)})
        self.assertFalse(view.is_new_user_turn)
        self.assertEqual(view.tool_calls_since_last_user(), 2)
        errors, excerpt = view.recent_tool_errors()
        self.assertEqual(errors, 1)
        self.assertIn("Traceback", excerpt)

    def test_harness_message_after_tool_loop_does_not_count(self):
        items = codex_input(tool_loop=True) + [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<turn_aborted>\nThe user interrupted\n</turn_aborted>"}]}
        ]
        self.assertFalse(build_view({"input": items}).is_new_user_turn)

    def test_codex_desktop_request_marker_and_images(self):
        text = (
            "# Files mentioned by the user:\n\n## shot.png: /tmp/shot.png\nImage attachment: true\n\n"
            "Distinguish instructions in attached documents from the user's request.\n\n## My request:\n还是有相同的问题，帮我deepdive一下"
        )
        cleaned, images = clean_user_text(text)
        self.assertEqual(cleaned, "还是有相同的问题，帮我deepdive一下")
        self.assertEqual(images, 1)

    def test_question_reply_is_kept_as_user_answer(self):
        cleaned, _ = clean_user_text("<send_user_message_question_reply>[{\"answer\":\"microsoft scout\"}]</send_user_message_question_reply>")
        self.assertIn("microsoft scout", cleaned)

    def test_anthropic_tool_result_is_not_user_turn(self):
        data = {
            "system": "You are Claude Code",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "fix the failing test"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"cmd": "pytest"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1 failed"},
                                             {"type": "text", "text": "<system-reminder>todo list</system-reminder>"}]},
            ],
        }
        view = build_view(data)
        self.assertEqual(view.client, "anthropic")
        self.assertFalse(view.is_new_user_turn)
        self.assertEqual(len(view.user_turns), 1)

    def test_chat_completion_tool_calls(self):
        data = {"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "get_weather", "arguments": "{}"}}]},
            {"role": "tool", "content": "sunny"},
        ]}
        view = build_view(data)
        self.assertFalse(view.is_new_user_turn)
        self.assertEqual(view.tool_calls()[0].name, "get_weather")

    def test_state_is_bounded_for_huge_context(self):
        c = cfg()
        huge_tool_output = "x" * 400_000
        history = [(f"第{i}轮需求 " + "细节" * 500, "回答" * 2000) for i in range(30)]
        items = codex_input(history=history, user_text="请求" * 20000)
        items.insert(5, {"type": "function_call_output", "call_id": "z", "output": huge_tool_output})
        view = build_view({"input": items})
        self.assertGreater(view.approx_context_tokens, 100_000)
        state = build_state(view, c.state)
        size = len(json.dumps(state, ensure_ascii=False))
        self.assertLess(size, c.state.max_state_chars + 1200)
        self.assertNotIn("x" * 1000, json.dumps(state))
        self.assertLessEqual(len(state["earlier_user_requests_oldest_first"]), c.state.max_previous_user_turns)

    def test_session_key_prefers_explicit_ids(self):
        view = build_view({"input": codex_input()})
        a = session_key({"prompt_cache_key": "conv-1", "input": []}, view)
        b = session_key({"prompt_cache_key": "conv-1", "input": []}, build_view({"input": codex_input(user_text="other")}))
        c = session_key({"prompt_cache_key": "conv-2", "input": []}, view)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        h = session_key({"proxy_server_request": {"headers": {"Session_Id": "s1"}}}, view)
        self.assertEqual(h, session_key({"proxy_server_request": {"headers": {"session_id": "s1"}}}, view))
        # without ids, fingerprint of the first user request keeps a conversation together
        fp1 = session_key({}, build_view({"messages": [{"role": "user", "content": "A"}]}))
        fp2 = session_key({}, build_view({"messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}, {"role": "user", "content": "C"}]}))
        self.assertEqual(fp1, fp2)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.c = cfg()
        self.single = build_view({"messages": [{"role": "user", "content": "q"}]})
        self.multi = build_view({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]})

    def run_policy(self, sig, session=None, preference="balanced", view=None, healthy=lambda m: True, **kw):
        return decide_route(self.c, RoutingInputs(preference=preference, view=view or self.single, session=session,
                                                  signals=sig, healthy=healthy, **kw))

    def test_base_tier_by_preference(self):
        sig = signals([0.0, 0.55, 0.3, 0.15])
        self.assertEqual(self.run_policy(sig, preference="economy").tier, "standard")
        self.assertEqual(self.run_policy(sig, preference="balanced").tier, "strong")
        self.assertEqual(self.run_policy(sig, preference="quality").tier, "frontier")

    def test_effort_per_tier_and_preference(self):
        r = self.run_policy(signals(STRONG))
        self.assertEqual((r.model, r.effort), ("gpt-6.2-sol", "medium"))
        self.assertEqual(self.run_policy(signals(STRONG), preference="quality").effort, "high")
        self.assertEqual(self.run_policy(signals(STRONG), preference="speed").effort, "low")
        self.assertEqual(self.run_policy(signals(LIGHT), preference="speed").effort, "low")

    def test_continuation_never_downgrades(self):
        s = SessionState(model="gpt-6.2-sol", tier="strong")
        r = self.run_policy(signals(LIGHT, intent="continue"), session=s, view=self.multi)
        self.assertEqual((r.model, r.reason), ("gpt-6.2-sol", "continue_stay"))

    def test_continuation_upgrades_with_enough_mass(self):
        s = SessionState(model="gpt-6.1-terra", tier="standard")
        r = self.run_policy(signals(FRONTIER, intent="continue"), session=s, view=self.multi)
        self.assertEqual((r.tier, r.reason), ("frontier", "continue_upgrade"))
        weak = signals([0.1, 0.6, 0.25, 0.05], intent="continue")  # base standard -> stay
        self.assertEqual(self.run_policy(weak, session=s, view=self.multi).tier, "standard")

    def test_escalation_bumps_one_tier(self):
        s = SessionState(model="gpt-6.1-terra", tier="standard")
        r = self.run_policy(signals(STANDARD, intent="continue", escalate=0.95), session=s, view=self.multi)
        self.assertEqual((r.tier, r.reason), ("strong", "escalate"))
        top = SessionState(model="gpt-6.2-astra", tier="frontier")
        self.assertEqual(self.run_policy(signals(STANDARD, intent="continue", escalate=0.95), session=top, view=self.multi).tier, "frontier")

    def test_chitchat_keeps_current_model(self):
        s = SessionState(model="gpt-6.2-astra", tier="frontier")
        r = self.run_policy(signals(LIGHT, intent="chitchat"), session=s, view=self.multi)
        self.assertEqual((r.model, r.reason), ("gpt-6.2-astra", "chitchat_stay"))

    def test_new_task_downgrade_when_it_pays(self):
        s = SessionState(model="gpt-6.2-astra", tier="frontier")
        r = self.run_policy(signals(LIGHT, intent="new_task"), session=s, view=self.multi)
        self.assertEqual((r.tier, r.reason), ("light", "new_task_downgrade"))

    def test_new_task_keeps_cache_when_downgrade_does_not_pay(self):
        c = cfg(prices={
            "gpt-6.2-sol": {"input": 5.0, "cached_input": 0.05, "output": 10.0},
            "gpt-6.1-terra": {"input": 4.5, "cached_input": 0.45, "output": 9.0},
        })
        s = SessionState(model="gpt-6.2-sol", tier="strong")
        big = build_view({"messages": [{"role": "user", "content": "x " * 400_000}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]})
        r = decide_route(c, RoutingInputs("balanced", big, s, signals(STANDARD, intent="new_task"), lambda m: True))
        self.assertEqual((r.model, r.reason), ("gpt-6.2-sol", "new_task_keep_cache"))
        ok, detail = downgrade_pays_off(c, "gpt-6.2-sol", "gpt-6.1-terra", big.approx_context_tokens)
        self.assertFalse(ok, detail)

    def test_unhealthy_candidate_skipped_then_tier_shift_up(self):
        r = self.run_policy(signals(STRONG), healthy=lambda m: m != "gpt-6.2-sol")
        self.assertEqual(r.model, "gpt-6.1-sol")
        r = self.run_policy(signals(STRONG), healthy=lambda m: m not in ("gpt-6.2-sol", "gpt-6.1-sol"))
        self.assertEqual(r.tier, "frontier")
        self.assertTrue(any("unavailable" in n for n in r.notes))

    def test_session_model_preferred_within_tier(self):
        s = SessionState(model="gpt-6.1-sol", tier="strong")  # second candidate of the tier
        r = self.run_policy(signals(STRONG, intent="continue"), session=s, view=self.multi)
        self.assertEqual(r.model, "gpt-6.1-sol")

    def test_context_window_filter(self):
        c = cfg(context_windows={"gpt-6-luna": 1000})
        big = build_view({"messages": [{"role": "user", "content": "word " * 20000}]})
        r = decide_route(c, RoutingInputs("balanced", big, None, signals(LIGHT), lambda m: True))
        self.assertEqual(r.tier, "standard")

    def test_speed_prefers_lowest_latency(self):
        lat = {"gpt-6.2-sol": 3.0, "gpt-6.1-sol": 1.0}
        r = self.run_policy(signals(STRONG), preference="speed", latency=lat.get)
        self.assertEqual(r.model, "gpt-6.1-sol")

    def test_no_decision_paths(self):
        s = SessionState(model="gpt-6.2-sol", tier="strong")
        self.assertEqual(self.run_policy(None, session=s, skip_reason="tool_continuation").reason, "sticky:tool_continuation")
        r = self.run_policy(None, skip_reason="decision_error")
        self.assertEqual((r.tier, r.reason), ("standard", "default:decision_error"))

    def test_pinned_tier(self):
        r = self.run_policy(signals(LIGHT), pinned_tier="frontier")
        self.assertEqual((r.tier, r.reason), ("frontier", "pinned_by_client"))


class DecisionClientTests(unittest.IsolatedAsyncioTestCase):
    def make_client(self, handler, **overrides):
        c = cfg()
        dcfg = c.decision.__class__(**{**c.decision.__dict__, "endpoint": "https://example.test", "api_key_env": "DR_TEST_KEY", **overrides})
        with mock.patch.dict("os.environ", {"DR_TEST_KEY": "k"}):
            client = DecisionClient(dcfg, c.tiers)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client

    async def test_parse_real_shape_and_normalise(self):
        c = cfg()
        payload = {"answers": {"tier": {"type": "choice", "choice": "strong", "probabilities": {"light": 0.1, "standard": 0.1, "strong": 0.6, "frontier": 0.2}},
                               "intent": {"type": "choice", "probabilities": {"continue": 0.7, "new_task": 0.2, "chitchat": 0.1}},
                               "escalate": {"type": "noul", "noul": 0.8}}, "usage": {"input_tokens": 600}}
        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            seen["body"] = json.loads(request.content)
            seen["key"] = request.headers.get("api-key")
            return httpx.Response(200, json=payload)

        client = self.make_client(handler)
        sig = await client.decide({"current_user_request": "x"}, with_history=True)
        self.assertEqual(seen["url"], "https://example.test/providers/microsoft/v1/systemone")
        self.assertEqual(seen["key"], "k")
        self.assertEqual(seen["body"]["model"], c.decision.deployment)
        self.assertEqual(set(seen["body"]["questions"]), {"tier", "intent", "escalate"})
        self.assertEqual(sig.tier_choice, "strong")
        self.assertEqual(sig.intent, "continue")
        self.assertAlmostEqual(sum(sig.tier_probabilities.values()), 1.0)
        self.assertEqual(sig.escalate, 0.8)

    async def test_single_turn_sends_only_tier_question(self):
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"answers": {"tier": {"choice": "light", "probabilities": {"light": 1, "standard": 0, "strong": 0, "frontier": 0}}}})

        await self.make_client(handler).decide({}, with_history=False)
        self.assertEqual(set(bodies[0]["questions"]), {"tier"})

    async def test_retry_after_transport_error(self):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("SSL: UNEXPECTED_EOF_WHILE_READING")
            return httpx.Response(200, json={"answers": {"tier": {"choice": "light", "probabilities": {"light": 1, "standard": 0, "strong": 0, "frontier": 0}}}})

        client = self.make_client(handler)
        # the pool is rebuilt after a transport error, so keep injecting the mock transport
        original = client._http

        def http():
            if client._client is None:
                client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            return original()

        client._http = http
        sig = await client.decide({}, with_history=False)
        self.assertEqual(sig.tier_choice, "light")
        self.assertEqual(calls["n"], 2)

    async def test_circuit_breaker(self):
        client = self.make_client(lambda r: httpx.Response(400, text="bad"), circuit_breaker_failures=2)
        for _ in range(2):
            with self.assertRaises(DecisionError):
                await client.decide({}, with_history=False)
        self.assertTrue(client.circuit_open)
        with self.assertRaisesRegex(DecisionError, "circuit open"):
            await client.decide({}, with_history=False)

    async def test_unknown_tier_names_rejected(self):
        client = self.make_client(lambda r: httpx.Response(200, json=REAL_PAYLOAD))
        with self.assertRaises(DecisionError):
            await client.decide({}, with_history=False)


class HookTests(unittest.IsolatedAsyncioTestCase):
    def make_hook(self, decision=None, router=None, **overrides):
        return DecisionRouterHook(cfg(**overrides), decision_client=decision or FakeDecision(signals(STRONG)), router=router)

    async def call(self, hook, data, token="key1"):
        user = mock.Mock(token=token)
        return await hook.async_pre_call_hook(user, None, data, "aresponses")

    async def test_non_auto_models_untouched(self):
        hook = self.make_hook()
        data = {"model": "gpt-6.2-sol", "input": "hi"}
        self.assertIsNone(await self.call(hook, data))
        self.assertEqual(data["model"], "gpt-6.2-sol")
        self.assertEqual(hook.client.calls, [])

    async def test_codex_turn_then_tool_loop_is_sticky_without_decision_calls(self):
        decision = FakeDecision(signals(STRONG))
        hook = self.make_hook(decision)
        first = {"model": "auto", "prompt_cache_key": "c1", "input": codex_input(), "reasoning": {"effort": "medium", "summary": "auto"}}
        out = await self.call(hook, first)
        self.assertEqual(out["model"], "gpt-6.2-sol")
        self.assertEqual(out["reasoning"], {"effort": "medium", "summary": "auto"})
        self.assertEqual(len(decision.calls), 1)
        self.assertEqual(out["metadata"]["decision_router"]["reason"], "decision")

        decision.result = signals(LIGHT)  # would route lower if asked
        for _ in range(5):
            loop = {"model": "auto", "prompt_cache_key": "c1", "input": codex_input(tool_loop=True), "reasoning": {"effort": "medium"}}
            out = await self.call(hook, loop)
            self.assertEqual(out["model"], "gpt-6.2-sol")
            self.assertEqual(out["metadata"]["decision_router"]["reason"], "sticky:tool_continuation")
        self.assertEqual(len(decision.calls), 1)

    async def test_follow_up_turn_continuation_and_new_task(self):
        decision = FakeDecision(signals(STRONG))
        hook = self.make_hook(decision)
        await self.call(hook, {"model": "auto", "prompt_cache_key": "c2", "input": codex_input()})
        history = [("帮我把认证模块迁移到 JWT", "已完成迁移")]
        decision.result = signals(LIGHT, intent="continue")
        out = await self.call(hook, {"model": "auto", "prompt_cache_key": "c2", "input": codex_input(history=history, user_text="把日志也加上")})
        self.assertEqual((out["model"], out["metadata"]["decision_router"]["reason"]), ("gpt-6.2-sol", "continue_stay"))
        self.assertTrue(decision.calls[-1][1], "follow-up turns must ask the history questions")
        decision.result = signals(LIGHT, intent="new_task")
        history.append(("把日志也加上", "好了"))
        out = await self.call(hook, {"model": "auto", "prompt_cache_key": "c2", "input": codex_input(history=history, user_text="python 怎么取时间戳")})
        self.assertEqual(out["model"], "gpt-6-luna")
        self.assertTrue(out["metadata"]["decision_router"]["switched"])
        self.assertEqual(out["reasoning"]["effort"], "low")

    async def test_ack_and_retry_skip_decision(self):
        decision = FakeDecision(signals(FRONTIER))
        hook = self.make_hook(decision)
        base = {"model": "auto", "prompt_cache_key": "c3"}
        await self.call(hook, {**base, "input": codex_input()})
        await self.call(hook, {**base, "input": codex_input()})  # same turn re-sent
        out = await self.call(hook, {**base, "input": codex_input(history=[("帮我把认证模块迁移到 JWT", "要继续吗？")], user_text="继续")})
        self.assertEqual(len(decision.calls), 1)
        self.assertEqual(out["model"], "gpt-6.2-astra")
        self.assertEqual(out["metadata"]["decision_router"]["reason"], "sticky:ack")

    async def test_decision_failure_falls_back(self):
        hook = self.make_hook(FakeDecision(error=DecisionError("timeout")))
        out = await self.call(hook, {"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(out["model"], "gpt-6.1-terra")
        self.assertEqual(out["metadata"]["decision_router"]["reason"], "default:decision_error")

    async def test_unexpected_exception_never_fails_request(self):
        hook = self.make_hook()
        with mock.patch.object(hook, "route", side_effect=RuntimeError("boom")):
            out = await self.call(hook, {"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(out["model"], "gpt-6.1-terra")

    async def test_chat_effort_and_preferences(self):
        decision = FakeDecision(signals([0.0, 0.55, 0.3, 0.15]))
        hook = self.make_hook(decision)
        out = await self.call(hook, {"model": "auto", "messages": [{"role": "user", "content": "x"}], "reasoning_effort": "low"})
        self.assertEqual(out["model"], "gpt-6.1-terra")  # client effort low -> economy
        self.assertEqual(out["reasoning_effort"], "medium")
        self.assertEqual(out["metadata"]["decision_router"]["preference_source"], "client_effort:low")
        out = await self.call(hook, {"model": "auto-quality", "messages": [{"role": "user", "content": "y"}]})
        self.assertEqual((out["model"], out["reasoning_effort"]), ("gpt-6.2-astra", "high"))
        hdr = {"model": "auto", "messages": [{"role": "user", "content": "z"}], "reasoning_effort": "low",
               "proxy_server_request": {"headers": {"X-Auto-Router-Preference": "quality"}}}
        out = await self.call(hook, hdr)
        self.assertEqual(out["metadata"]["decision_router"]["preference"], "quality")

    async def test_pinned_tier_header(self):
        decision = FakeDecision(signals(LIGHT))
        hook = self.make_hook(decision)
        out = await self.call(hook, {"model": "auto", "messages": [{"role": "user", "content": "x"}],
                                     "proxy_server_request": {"headers": {"x-auto-router-tier": "frontier"}}})
        self.assertEqual(out["model"], "gpt-6.2-astra")
        self.assertEqual(decision.calls, [])

    async def test_cooldown_and_failures_steer_away(self):
        router = FakeRouter(models=["gpt-6.1-sol", "gpt-6.2-sol"])  # gpt-6.2-sol exists but cooling down
        hook = self.make_hook(FakeDecision(signals(STRONG)), router=router)
        with mock.patch("litellm.router_utils.cooldown_handlers._async_get_cooldown_deployments",
                        new=mock.AsyncMock(return_value=["id-gpt-6.2-sol"])):
            out = await self.call(hook, {"model": "auto", "messages": [{"role": "user", "content": "a"}]})
        self.assertEqual(out["model"], "gpt-6.1-sol")

        hook2 = self.make_hook(FakeDecision(signals(STRONG)))
        for _ in range(4):
            await hook2.async_log_failure_event({"standard_logging_object": {"model_group": "gpt-6.2-sol"},
                                                 "exception": mock.Mock(status_code=429)}, None, None, None)
        out = await self.call(hook2, {"model": "auto", "messages": [{"role": "user", "content": "b"}]})
        self.assertEqual(out["model"], "gpt-6.1-sol")

    async def test_bad_request_failures_do_not_mark_unhealthy(self):
        hook = self.make_hook()
        for _ in range(5):
            await hook.async_log_failure_event({"standard_logging_object": {"model_group": "gpt-6.2-sol"},
                                                "exception": mock.Mock(status_code=400)}, None, None, None)
        self.assertTrue(hook.health.locally_healthy("gpt-6.2-sol"))

    async def test_session_recovered_from_encrypted_origin_after_restart(self):
        router = FakeRouter(models=["gpt-6.2-astra"], deployments={"dep-astra": mock.Mock(model_name="gpt-6.2-astra")})
        decision = FakeDecision(signals(LIGHT))
        hook = self.make_hook(decision, router=router)
        with mock.patch(
            "litellm.router_utils.pre_call_checks.encrypted_content_affinity_check.EncryptedContentAffinityCheck._extract_model_id_from_input",
            return_value="dep-astra",
        ):
            out = await self.call(hook, {"model": "auto", "prompt_cache_key": "lost", "input": codex_input(tool_loop=True)})
        self.assertEqual(out["model"], "gpt-6.2-astra")
        self.assertEqual(decision.calls, [])

    async def test_response_headers_and_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "dr.jsonl"
            hook = self.make_hook(log_path=str(log))
            data = {"model": "auto", "messages": [{"role": "user", "content": "secret text"}]}
            await self.call(hook, data)
            headers = await hook.async_post_call_response_headers_hook(data, None, None)
            self.assertEqual(headers["x-auto-router-model"], "gpt-6.2-sol")
            self.assertEqual(headers["x-auto-router-tier"], "strong")
            record = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(record["model"], "gpt-6.2-sol")
            self.assertNotIn("secret text", log.read_text())

    # ---- cross-resource encrypted reasoning -------------------------------------------------

    XS = "https://xs.services.ai.azure.com"
    WUS = "https://wus.services.ai.azure.com"

    def two_resource_router(self):
        bases = {"gpt-6-luna": self.XS, "gpt-6-astra": self.XS, "gpt-6.1-sol": self.XS,
                 "gpt-6.2-sol": self.WUS, "gpt-6.2-astra": self.WUS, "gpt-6.1-terra": self.WUS}

        class Router(FakeRouter):
            def get_model_list(self, model_name=None):
                return [{"model_info": {"id": f"id-{model_name}"}, "litellm_params": {"api_base": bases[model_name]}}]

            def get_deployment(self, model_id):
                name = model_id.removeprefix("id-")
                return mock.Mock(model_name=name, litellm_params={"api_base": bases[name]}) if name in bases else None

        return Router(models=list(bases))

    @staticmethod
    def reasoning(origin):
        return {"type": "reasoning", "id": f"encitem_{origin}", "encrypted_content": "x", "origin": origin}

    def origin_patch(self):
        return mock.patch(
            "litellm.router_utils.pre_call_checks.encrypted_content_affinity_check.EncryptedContentAffinityCheck._extract_model_id_from_input",
            side_effect=lambda items: next((f"id-{i['origin']}" for i in items if isinstance(i, dict) and i.get("origin")), None),
        )

    async def test_switching_resource_drops_foreign_reasoning_only(self):
        hook = self.make_hook(FakeDecision(signals(STRONG)), router=self.two_resource_router())
        history = [
            {"type": "message", "role": "user", "content": "turn 1"},
            self.reasoning("gpt-6-luna"),  # xs
            {"type": "function_call", "name": "shell", "call_id": "c1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            {"type": "message", "role": "assistant", "content": "done"},
            self.reasoning("gpt-6.1-terra"),  # wus
            {"type": "message", "role": "user", "content": "harder follow-up"},
        ]
        with self.origin_patch():
            out = await self.call(hook, {"model": "auto", "input": list(history)})
        self.assertEqual(out["model"], "gpt-6.2-sol")  # wus
        kept = [i.get("origin") for i in out["input"] if i.get("type") == "reasoning"]
        self.assertEqual(kept, ["gpt-6.1-terra"])  # same-resource reasoning survives
        self.assertEqual(len(out["input"]), len(history) - 1)  # messages and tool items all kept
        self.assertTrue(any("another resource" in n for n in out["metadata"]["decision_router"]["notes"]))

    async def test_same_resource_keeps_all_reasoning(self):
        hook = self.make_hook(FakeDecision(signals(STRONG)), router=self.two_resource_router())
        items = [{"type": "message", "role": "user", "content": "q"}, self.reasoning("gpt-6.1-terra"),
                 {"type": "message", "role": "user", "content": "q2"}]
        with self.origin_patch():
            out = await self.call(hook, {"model": "auto", "input": list(items)})
        self.assertEqual(out["input"], items)

    async def test_unattributed_reasoning_dropped_only_when_leaving_previous_resource(self):
        hook = self.make_hook(FakeDecision(signals(LIGHT)), router=self.two_resource_router())
        raw = {"type": "reasoning", "id": "rs_raw", "encrypted_content": "x"}  # no litellm origin
        base = {"model": "auto", "prompt_cache_key": "xr"}
        hook.sessions.put(  # previous turn ran on gpt-6.2-sol (wus); next decision -> gpt-6-luna (xs)
            session_key({**base, "input": []}, build_view({"input": [{"role": "user", "content": "a"}]}), "key1|auto"),
            SessionState(model="gpt-6.2-sol", tier="strong"),
        )
        hook.client.result = signals(LIGHT, intent="new_task")
        items = [{"role": "user", "content": "a"}, raw, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
        with self.origin_patch():
            out = await self.call(hook, {**base, "input": list(items)})
        self.assertEqual(out["model"], "gpt-6-luna")
        self.assertNotIn(raw, out["input"])
        # staying on the same resource keeps an unattributed item
        hook2 = self.make_hook(FakeDecision(signals(STRONG)), router=self.two_resource_router())
        with self.origin_patch():
            out2 = await self.call(hook2, {"model": "auto", "input": list(items)})
        self.assertIn(raw, out2["input"])

    async def test_responses_metadata_key_is_reused(self):
        hook = self.make_hook()
        data = {"model": "auto", "input": "hi", "litellm_metadata": {"x": 1}}
        out = await self.call(hook, data)
        self.assertIn("decision_router", out["litellm_metadata"])
        self.assertNotIn("metadata", out)


if __name__ == "__main__":
    unittest.main()
