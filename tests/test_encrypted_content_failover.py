"""Deterministic HTTP-level tests for GPT encrypted-content failover.

Run: .venv/bin/python -m unittest discover -s tests -p test_encrypted_content_failover.py -v
No Azure calls or credentials are required; all async HTTP sends are intercepted.
"""
from __future__ import annotations

import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import httpx
import litellm
import yaml
from dotenv import dotenv_values
from litellm import Router
from litellm.exceptions import AuthenticationError, BadRequestError, ServiceUnavailableError
from litellm.proxy.types_utils.utils import get_instance_fn
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
    EncryptedContentAffinityCheck,
)
from litellm.types.router import RetryPolicy

from encrypted_content_failover import EncryptedContentFailoverHook


ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-6-sol"


class EncryptedContentFailoverTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.model_name = MODEL
        self.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        env = dotenv_values(ROOT / ".env")
        nodes = deepcopy([node for node in self.config["model_list"] if node["model_name"] == MODEL])
        if len(nodes) == 1:
            # config.yaml serves gpt-6-sol from one resource only; simulate a same-model peer on the
            # second resource (AZURE_OPENAI_BASE_WUS). HTTP is intercepted, so it never has to exist.
            peer = deepcopy(nodes[0])
            peer["litellm_params"]["api_base"] = "os.environ/AZURE_OPENAI_BASE_WUS"
            nodes.append(peer)
        self.assertEqual(len(nodes), 2)
        for index, node in enumerate(nodes):
            params = node["litellm_params"]
            for key in ("api_base", "api_version"):
                value = params[key]
                if value.startswith("os.environ/"):
                    name = value.split("/", 1)[1]
                    params[key] = os.environ.get(name) or env.get(name) or {
                        "api_base": "https://original.services.ai.azure.com"
                        if index == 0 else "https://peer.services.ai.azure.com",
                        "api_version": "2025-04-01-preview",
                    }[key]
            params["azure_ad_token"] = "offline-test-token"
            node["model_info"] = {"id": f"sol-{index}"}
        self.assertNotEqual(nodes[0]["litellm_params"]["api_base"], nodes[1]["litellm_params"]["api_base"])
        self.saved_callbacks = list(litellm.callbacks)
        self.saved_async_callbacks = list(litellm._async_success_callback)
        self.saved_failure_callbacks = list(litellm._async_failure_callback)
        litellm.callbacks = []
        self.router = Router(
            model_list=nodes,
            model_group_retry_policy=self.config["router_settings"]["model_group_retry_policy"],
            num_retries=0,
            retry_after=0,
        )
        self.hook = EncryptedContentFailoverHook(router=self.router)
        litellm.logging_callback_manager.add_litellm_callback(self.hook)
        self.calls: list[tuple[str, dict]] = []
        self.failures: dict[str, int | type[httpx.RequestError]] = {}
        self.transport = patch.object(httpx.AsyncClient, "send", autospec=True, side_effect=self.send)
        self.transport.start()

    async def asyncTearDown(self) -> None:
        self.transport.stop()
        litellm.callbacks = self.saved_callbacks
        litellm._async_success_callback = self.saved_async_callbacks
        litellm._async_failure_callback = self.saved_failure_callbacks

    async def send(self, client: httpx.AsyncClient, request: httpx.Request, **kwargs) -> httpx.Response:
        self.assertEqual(request.method, "POST")
        self.assertIn("/responses", request.url.path)
        body = json.loads(request.content)
        host = request.url.host
        self.calls.append((host, deepcopy(body)))
        if host in self.failures:
            code = self.failures[host]
            if not isinstance(code, int):
                raise code("injected connection failure", request=request)
            return httpx.Response(
                code,
                json={"error": {"message": "injected resource failure", "code": str(code), "type": "server_error"}},
                headers={"retry-after": "0"},
                request=request,
            )
        response_data = {
            "id": "resp_offline",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": self.model_name,
            "output": [
                {"id": "rs_offline", "type": "reasoning", "summary": [], "encrypted_content": "new-ciphertext"},
                {
                    "id": "msg_offline",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "done", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
        }
        if body.get("stream"):
            events = [
                {"type": "response.output_item.done", "sequence_number": 0, "output_index": 0, "item": response_data["output"][0]},
                {
                    "type": "response.output_text.delta",
                    "sequence_number": 1,
                    "item_id": "msg_offline",
                    "output_index": 1,
                    "content_index": 0,
                    "delta": "done",
                    "logprobs": [],
                },
                {"type": "response.completed", "sequence_number": 2, "response": response_data},
            ]
            return httpx.Response(
                200,
                text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events),
                headers={"content-type": "text/event-stream"},
                request=request,
            )
        return httpx.Response(200, json=response_data, request=request)

    def use_model_group(
        self, model_name: str, provider_model: str | None = None, base_model: str | None = None
    ) -> None:
        nodes = deepcopy(self.router.model_list)
        for node in nodes:
            node["model_name"] = model_name
            node["litellm_params"]["model"] = provider_model or f"azure/{model_name}"
            if base_model:
                node["model_info"]["base_model"] = base_model
        self.router = Router(
            model_list=nodes,
            model_group_retry_policy=deepcopy(self.config["router_settings"]["model_group_retry_policy"]),
            num_retries=0,
            retry_after=0,
        )
        self.hook.router = self.router
        self.model_name = model_name
        self.calls.clear()
        self.failures.clear()

    def host(self, index: int) -> str:
        return httpx.URL(self.router.model_list[index]["litellm_params"]["api_base"]).host

    def followup(self, origin: int = 0) -> list[dict]:
        wrapped = ResponsesAPIRequestUtils._wrap_encrypted_content_with_model_id(
            encrypted_content="original-ciphertext", model_id=f"sol-{origin}"
        )
        return [
            {"type": "reasoning", "encrypted_content": wrapped, "summary": []},
            {"role": "user", "content": "Calculate 2 + 2."},
            {"type": "function_call", "id": "fc_local", "call_id": "call_local", "name": "add", "arguments": '{"left":2,"right":2}'},
            {"type": "function_call_output", "call_id": "call_local", "output": "4"},
            {"role": "assistant", "content": "The result is 4."},
            {"role": "user", "content": "Continue and say done."},
        ]

    async def call(self, request_input: list[dict]):
        return await self.router.aresponses(
            model=self.model_name,
            input=request_input,
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=32,
        )

    def cool_down(self, index: int, status: int = 503) -> None:
        self.router.cooldown_cache.add_deployment_to_cooldown(
            model_id=f"sol-{index}",
            original_exception=ServiceUnavailableError(message="injected cooldown", llm_provider="azure", model=self.model_name),
            exception_status=status,
            cooldown_time=60,
        )

    async def assert_failover(self, status: int | type[httpx.RequestError], origin: int = 0) -> None:
        request_input = self.followup(origin)
        original = deepcopy(request_input)
        self.failures[self.host(origin)] = status
        response = await self.call(request_input)
        self.assertEqual(response.status, "completed")
        self.assertEqual(self.calls[0][0], self.host(origin))
        self.assertEqual(self.calls[0][1]["input"][0]["encrypted_content"], "original-ciphertext")
        self.assertEqual(self.calls[-1][0], self.host(1 - origin))
        self.assertEqual(self.calls[-1][1]["input"], original[1:])
        self.assertEqual(request_input, original)
        next_input = [item.model_dump() for item in response.output if item.type == "reasoning"]
        next_input.append({"role": "user", "content": "Continue."})
        self.assertEqual(self.hook._extract_model_id_from_input(next_input), f"sol-{1 - origin}")
        await self.call(next_input)
        self.assertEqual(self.calls[-1][0], self.host(1 - origin))

    async def test_healthy_origin_preserves_ciphertext(self) -> None:
        await self.call(self.followup())
        self.assertEqual([host for host, _ in self.calls], [self.host(0)])
        self.assertEqual(self.calls[0][1]["input"][0]["encrypted_content"], "original-ciphertext")

    async def test_full_history_prefers_latest_origin_after_old_origin_recovers(self) -> None:
        history = self.followup()
        latest = {
            "type": "reasoning",
            "summary": [],
            "encrypted_content": ResponsesAPIRequestUtils._wrap_encrypted_content_with_model_id(
                encrypted_content="latest-ciphertext", model_id="sol-1"
            ),
        }
        history.extend([latest, {"role": "user", "content": "Keep going."}])
        original = deepcopy(history)
        await self.call(history)
        self.assertEqual([host for host, _ in self.calls], [self.host(1)])
        sent = self.calls[0][1]["input"]
        self.assertEqual(sent[:-2], original[1:-2])
        self.assertEqual(sent[-2]["encrypted_content"], "latest-ciphertext")
        self.assertEqual(sent[-1], original[-1])
        self.assertEqual(history, original)

    async def test_inflight_429_switches_resources(self) -> None:
        await self.assert_failover(429)

    async def test_inflight_503_switches_resources(self) -> None:
        await self.assert_failover(503)

    async def test_inflight_500_switches_resources(self) -> None:
        await self.assert_failover(500)

    async def test_timeout_switches_resources(self) -> None:
        await self.assert_failover(httpx.ReadTimeout)

    async def test_connection_failure_switches_resources(self) -> None:
        await self.assert_failover(httpx.ConnectError)

    async def test_failover_from_new_resource_to_original(self) -> None:
        await self.assert_failover(429, origin=1)

    async def test_precooled_origin_skips_origin_http(self) -> None:
        self.cool_down(0)
        original = self.followup()
        await self.call(original)
        self.assertEqual([host for host, _ in self.calls], [self.host(1)])
        self.assertEqual(self.calls[0][1]["input"], original[1:])

    async def test_encoded_item_id_without_content_wrapper_can_fail_over(self) -> None:
        response = await self.call(self.followup())
        item = next(item.model_dump() for item in response.output if item.type == "reasoning")
        item["encrypted_content"] = "new-ciphertext"
        self.assertEqual(self.hook._extract_model_id_from_input([item]), "sol-0")
        self.calls.clear()
        self.cool_down(0)
        history = [item, {"role": "user", "content": "Continue."}]
        await self.call(history)
        self.assertEqual([host for host, _ in self.calls], [self.host(1)])
        self.assertEqual(self.calls[0][1]["input"], history[1:])

    async def test_nonretryable_400_is_not_failed_over(self) -> None:
        self.failures[self.host(0)] = 400
        with self.assertRaises(BadRequestError):
            await self.call(self.followup())
        self.assertEqual([host for host, _ in self.calls], [self.host(0)])

    async def test_nonretryable_401_is_not_failed_over(self) -> None:
        self.failures[self.host(0)] = 401
        with self.assertRaises(AuthenticationError):
            await self.call(self.followup())
        self.assertEqual([host for host, _ in self.calls], [self.host(0)])

    async def test_builtin_affinity_blocks_cross_resource_baseline(self) -> None:
        self.cool_down(0)
        builtin = EncryptedContentAffinityCheck(router=self.router)
        with self.assertRaises(ServiceUnavailableError):
            await builtin.async_filter_deployments(
                MODEL, [self.router.model_list[1]], None,
                {"input": self.followup(), "litellm_metadata": {}},
            )
        self.assertEqual(self.calls, [])

    async def test_same_resource_peer_preserves_ciphertext_with_entra_auth(self) -> None:
        self.cool_down(0)
        peer = deepcopy(self.router.model_list[0])
        peer["model_info"]["id"] = "same-resource-peer"
        request = {"input": self.followup(), "litellm_metadata": {}}
        selected = await self.hook.async_filter_deployments(
            MODEL, [self.router.model_list[1], peer], None, request
        )
        self.assertEqual(selected, [peer])
        modified = await self.hook.async_pre_call_deployment_hook(
            {**request, **peer["litellm_params"]}, "aresponses"
        )
        self.assertIsNone(modified)
        self.assertIn("encrypted_content", request["input"][0])

    async def test_different_gpt_model_groups_are_not_cross_resource_candidates(self) -> None:
        self.cool_down(0)
        peer = deepcopy(self.router.model_list[1])
        peer["model_name"] = "gpt-6-astra"
        with self.assertRaises(ServiceUnavailableError):
            await self.hook.async_filter_deployments(
                "gpt-6-astra", [peer], None,
                {"input": self.followup(), "litellm_metadata": {}},
            )

    async def test_all_configured_gpt_groups_switch_resources(self) -> None:
        groups = sorted({node["model_name"] for node in self.config["model_list"] if node["model_name"].startswith("gpt-")})
        for model_name in groups:
            with self.subTest(model=model_name):
                self.use_model_group(model_name)
                await self.assert_failover(429)
                self.assertIn(model_name, self.router.model_group_retry_policy)

    async def test_new_gpt_group_automatically_gets_retry_policy(self) -> None:
        self.use_model_group("gpt-future-sol", base_model="gpt-5.4")
        self.assertNotIn(self.model_name, self.router.model_group_retry_policy)
        await self.assert_failover(500)

    async def test_gpt_under_alias_switches_resources(self) -> None:
        self.use_model_group("assistant-primary", provider_model="azure/gpt-6-sol")
        await self.assert_failover(503)

    async def test_gpt_base_model_with_opaque_deployment_name_switches_resources(self) -> None:
        self.use_model_group("assistant-primary", provider_model="azure/sol", base_model="gpt-5.4")
        await self.assert_failover(429)

    async def test_gpt_without_encrypted_history_retries(self) -> None:
        self.use_model_group("gpt-5.4")
        self.failures[self.host(0)] = 429
        history = [{"role": "user", "content": "Say done."}]
        with patch("litellm.router_strategy.simple_shuffle.random.choice", side_effect=lambda choices: choices[0]):
            response = await self.call(history)
        self.assertEqual(response.status, "completed")
        self.assertEqual([host for host, _ in self.calls], [self.host(0), self.host(1)])
        self.assertTrue(all(body["input"] == history for _, body in self.calls))

    async def test_explicit_gpt_retry_policy_is_preserved(self) -> None:
        policy = RetryPolicy(DefaultRetries=0, RateLimitErrorRetries=0)
        self.router.model_group_retry_policy[MODEL] = policy
        self.failures[self.host(0)] = 429
        with self.assertRaises(litellm.RateLimitError):
            await self.call(self.followup())
        self.assertIs(self.router.model_group_retry_policy[MODEL], policy)
        self.assertEqual([host for host, _ in self.calls], [self.host(0)])

    async def test_explicit_model_group_allowlist_can_disable_gpt_failover(self) -> None:
        self.hook.model_groups = ()
        self.cool_down(0)
        with self.assertRaises(ServiceUnavailableError):
            await self.call(self.followup())
        self.assertEqual(self.calls, [])

    async def test_non_gpt_group_keeps_strict_affinity(self) -> None:
        self.use_model_group("claude-sonnet-4")
        self.cool_down(0)
        with self.assertRaises(ServiceUnavailableError):
            await self.hook.async_filter_deployments(
                self.model_name, [self.router.model_list[1]], None,
                {"input": self.followup(), "litellm_metadata": {}},
            )
        self.assertNotIn(self.model_name, self.router.model_group_retry_policy)
        self.assertFalse(self.hook._is_failover_enabled(None))

    async def test_all_nodes_unavailable_returns_error_without_http(self) -> None:
        self.cool_down(0)
        self.cool_down(1)
        with self.assertRaises(ServiceUnavailableError):
            await self.call(self.followup())
        self.assertEqual(self.calls, [])

    async def test_no_plaintext_history_refuses_cross_resource_send(self) -> None:
        self.cool_down(0)
        with self.assertRaises(BadRequestError):
            await self.call(self.followup()[:1])
        self.assertEqual(self.calls, [])

    async def test_previous_response_id_refuses_cross_resource_send(self) -> None:
        self.cool_down(0)
        with self.assertRaises(BadRequestError):
            await self.router.aresponses(
                model=MODEL, input=self.followup(), store=False, previous_response_id="resp_remote"
            )
        self.assertEqual(self.calls, [])

    async def test_streaming_429_failover_encodes_new_origin(self) -> None:
        self.failures[self.host(0)] = 429
        original = self.followup()
        stream = await self.router.aresponses(
            model=MODEL, input=original, store=False,
            include=["reasoning.encrypted_content"], max_output_tokens=32, stream=True,
        )
        events = [event.model_dump() async for event in stream]
        reasoning = next(event["item"] for event in events if event["type"] == "response.output_item.done")
        self.assertEqual(self.hook._extract_model_id_from_input([reasoning]), "sol-1")
        self.assertEqual(self.calls[0][0], self.host(0))
        self.assertEqual(self.calls[-1][0], self.host(1))
        self.assertEqual(self.calls[-1][1]["input"], original[1:])

    async def test_config_callback_loads_and_binds_proxy_router(self) -> None:
        callback = get_instance_fn(
            self.config["litellm_settings"]["callbacks"][0], config_file_path=str(ROOT / "config.yaml")
        )
        self.assertIsNone(callback.model_groups)
        self.assertNotIn("encrypted_content_affinity", self.config["router_settings"].get("optional_pre_call_checks", []))
        with patch("litellm.proxy.proxy_server.llm_router", self.router):
            selected = await callback.async_filter_deployments(
                MODEL, self.router.model_list, None,
                {"input": self.followup(), "litellm_metadata": {}},
            )
        self.assertEqual(selected, [self.router.model_list[0]])
        self.assertIs(callback.router, self.router)
        with patch("litellm.proxy.proxy_server.llm_router", None):
            await callback.async_filter_deployments(
                MODEL, self.router.model_list, None,
                {"input": "new request", "litellm_metadata": {}},
            )
        self.assertIsNone(callback.router)


if __name__ == "__main__":
    unittest.main()