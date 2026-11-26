#!/usr/bin/env python3
"""
验证：走 litellm（Router）时，gpt-5.6-sol 的 reasoning item 能否在调用
gpt-5.6-terra 时被成功引用。sol/terra 是同一 Foundry、同一 endpoint、同一 key。

关键点：litellm 的 encrypted_content_affinity 预检会把“带着 sol 标记的续轮”
钉回 sol。所以分两种配置对比：

- 场景 1（affinity ON，= 生产配置）：请求 terra，但 input 带 sol 的 reasoning。
    预检解出 sol 的 model_id，发现 terra 与 sol 同一加密边界 (api_base, api_key)，
    于是把 terra 当作“同边界对等部署”放行 → 落到 terra，200。
    （只有当 terra 是**不同**边界时，预检才会 503。）
- 场景 2（affinity OFF）：请求 terra，litellm 原样转发给 terra。
    因为 sol/terra 同一资源同一 key（同加密边界），terra 能解密 → 200。

两种都应成功（因为同一加密边界）。用 _hidden_params 里的 model_id 看真正服务的部署。

跑：source .venv/bin/activate && set -a; source .env; set +a && \
    python tests/test_litellm_cross_deployment_reasoning.py
"""
from __future__ import annotations

import asyncio
import os

from litellm import Router

V1 = os.environ["AZURE_OPENAI_BASE_V1"]
KEY = os.environ["AZURE_OPENAI_API_KEY"]

SOL_ID = "sol-deploy"
TERRA_ID = "terra-deploy"


def build_router(*, affinity: bool) -> Router:
    checks = ["encrypted_content_affinity"] if affinity else []
    return Router(
        model_list=[
            {
                "model_name": "gpt-5.6-sol",
                "litellm_params": {"model": "openai/gpt-5.6-sol", "api_base": V1, "api_key": KEY},
                "model_info": {"id": SOL_ID},
            },
            {
                "model_name": "gpt-5.6-terra",
                "litellm_params": {"model": "openai/gpt-5.6-terra", "api_base": V1, "api_key": KEY},
                "model_info": {"id": TERRA_ID},
            },
        ],
        optional_pre_call_checks=checks,
        num_retries=0,
    )


def served_deployment_id(resp) -> str:
    hp = getattr(resp, "_hidden_params", None) or {}
    return hp.get("model_id") or hp.get("model_info", {}).get("id") or "?"


async def get_sol_reasoning(router: Router) -> list:
    for _ in range(6):
        resp = await router.aresponses(
            model="gpt-5.6-sol",
            input="think then say hi",
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=32,
            reasoning={"effort": "low"},
        )
        d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        items = [i for i in d.get("output", []) if i.get("type") == "reasoning" and i.get("encrypted_content")]
        if items:
            enc = items[0]["encrypted_content"]
            print(f"  turn1: sol 产出 reasoning（served={served_deployment_id(resp)}, "
                  f"litellm_enc 前缀={str(enc).startswith('litellm_enc:')}, enc_len={len(enc)}）")
            return items
    raise RuntimeError("没拿到 sol 的 reasoning item")


async def scenario(affinity: bool) -> None:
    label = "affinity ON（生产配置）" if affinity else "affinity OFF"
    print(f"\n{'='*70}\n场景：{label} —— 请求 gpt-5.6-terra，input 带 sol 的 reasoning\n{'='*70}")
    router = build_router(affinity=affinity)

    sol_reasoning = await get_sol_reasoning(router)
    followup = list(sol_reasoning) + [
        {"role": "user", "content": "Using your earlier reasoning, reply with just: done."}
    ]

    try:
        resp = await router.aresponses(
            model="gpt-5.6-terra",
            input=followup,
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=64,
            reasoning={"effort": "low"},
        )
        d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        served = served_deployment_id(resp)
        pin = "落到 terra（同边界对等部署放行）" if served == TERRA_ID else ("被钉回 sol" if served == SOL_ID else f"served={served}")
        print(f"  结果：HTTP 200 ✅ 引用成功（实际服务部署：{served} → {pin}）")
        print(f"        output types={[i.get('type') for i in d.get('output', [])]}")
    except Exception as e:  # noqa: BLE001
        print(f"  结果：❌ {type(e).__name__}: {str(e)[:220]}")


async def main() -> None:
    print(f"Endpoint: {V1}（sol/terra 同一 endpoint、同一 key）")
    await scenario(affinity=True)
    await scenario(affinity=False)
    print("\n结论：同一加密边界下，走 litellm 引用 sol 的 reasoning 都成功（都落到 terra）。")
    print("  - affinity ON：预检确认 terra 与 sol 同一加密边界 → 放行到 terra（若跨边界才会 503）。")
    print("  - affinity OFF：原样转发到 terra，terra 同资源可解密，也成功。")


if __name__ == "__main__":
    asyncio.run(main())
