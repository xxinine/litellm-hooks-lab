#!/usr/bin/env python3
"""
真实资源端到端复现（走真实 litellm Router + 真实 Azure gpt-5.6-sol/terra/luna）。

事实（已用 tests/test_real_encrypted_content.py 实测）：
- 本 Foundry 上 sol/terra/luna 在**同一资源、同一 key** => 同一加密边界；
  Azure 会接受把 sol 的 encrypted_content 送给 terra/luna（HTTP 200）。

因此两种拓扑：
- 场景 A（本资源真实拓扑，三者同一 (api_base, api_key)）：
    sol 冷却后，带 encrypted_content 的续轮 fallback 到 terra 成功返回 200。
    => 亲和性检查 + fallback 正常兜底。
- 场景 B（复刻客户拓扑：三者不同加密边界）：
    把 terra/luna 配成不同 (api_base/api_key)。sol 冷却后，续轮的 encrypted_content
    被亲和性预检钉死在 sol；fallback 到 terra/luna 因不在同一边界被 fail-fast，
    级联 503 —— 与客户日志逐字一致。terra/luna 的假 key 不会被真正用到
    （预检在发 HTTP 前就拒了）。

两个场景的第一轮都是**真实调用 Azure**，encrypted_content 是**真实**的。

跑：source .venv/bin/activate && set -a; source .env; set +a && python tests/test_real_repro_litellm.py
"""
from __future__ import annotations
import asyncio
import os

from litellm import Router
from litellm.exceptions import ServiceUnavailableError

V1 = os.environ["AZURE_OPENAI_BASE_V1"]
KEY = os.environ["AZURE_OPENAI_API_KEY"]
SOL_ID = "sol-real-1"


def build_router(*, cross_boundary: bool) -> Router:
    def row(name: str, mid: str, *, real: bool) -> dict:
        if real:
            api_base, api_key = V1, KEY
        else:
            # 复刻客户：不同加密边界。假 key 不会被真正用到（预检先拒）。
            api_base, api_key = V1, f"different-boundary-key-for-{name}"
        return {
            "model_name": name,
            "litellm_params": {"model": f"openai/{name}", "api_base": api_base, "api_key": api_key},
            "model_info": {"id": mid},
        }

    peers_real = not cross_boundary
    return Router(
        model_list=[
            row("gpt-5.6-sol", SOL_ID, real=True),
            row("gpt-5.6-terra", "terra-real-1", real=peers_real),
            row("gpt-5.6-luna", "luna-real-1", real=peers_real),
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        fallbacks=[
            {"gpt-5.6-sol": ["gpt-5.6-terra"]},
            {"gpt-5.6-terra": ["gpt-5.6-luna"]},
        ],
        num_retries=0,
    )


async def turn1_get_followup(router: Router) -> list:
    resp = await router.aresponses(
        model="gpt-5.6-sol",
        input="think then say hi",
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=32,
        reasoning={"effort": "low"},
    )
    d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    reasoning_items = [i for i in d.get("output", []) if i.get("type") == "reasoning" and i.get("encrypted_content")]
    enc0 = reasoning_items[0]["encrypted_content"] if reasoning_items else ""
    print(f"  turn1 真实调用 sol 成功；拿到 {len(reasoning_items)} 个带 encrypted_content 的 reasoning item")
    print(f"  litellm 已把 model_id 编码进内容：litellm_enc 前缀={str(enc0).startswith('litellm_enc:')}")
    return reasoning_items + [{"role": "user", "content": "now say the word done."}]


def cool_down_sol(router: Router) -> None:
    router.cooldown_cache.add_deployment_to_cooldown(
        model_id=SOL_ID,
        original_exception=ServiceUnavailableError(message="sol down", llm_provider="openai", model="gpt-5.6-sol"),
        exception_status=503,
        cooldown_time=60,
    )
    print("  已把 sol 部署打入 cooldown（模拟限流/暂不可用）")


async def scenario(cross_boundary: bool) -> None:
    label = "复刻客户拓扑：三者不同加密边界" if cross_boundary else "本资源真实拓扑：三者同一加密边界"
    print(f"\n{'='*74}\n场景：{label}\n{'='*74}")
    router = build_router(cross_boundary=cross_boundary)

    followup = await turn1_get_followup(router)
    cool_down_sol(router)

    print("  turn2：带着 sol 的真实 encrypted_content 再次请求 gpt-5.6-sol …")
    try:
        resp = await router.aresponses(
            model="gpt-5.6-sol",
            input=followup,
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=32,
            reasoning={"effort": "low"},
        )
        d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        print(f"  结果：HTTP 200 成功。fallback 真实落到了对等部署，输出类型={[i.get('type') for i in d.get('output',[])]}")
        print("  >>> 同一加密边界下，亲和性检查放行 fallback，请求被成功兜底。")
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        print(f"  结果：{type(e).__name__}: {msg[:260]}")
        if "encryption boundary is configured" in msg and "Cannot connect" not in msg:
            print("  >>> 复现客户 503：跨加密边界，encrypted_content 无法被任何 fallback 接住。")


async def main() -> None:
    await scenario(cross_boundary=False)  # 本资源真实拓扑：应成功兜底
    await scenario(cross_boundary=True)   # 复刻客户：应级联 503


if __name__ == "__main__":
    asyncio.run(main())
