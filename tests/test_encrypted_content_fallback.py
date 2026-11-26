#!/usr/bin/env python3
"""
复现客户的 503：
    litellm.ServiceUnavailableError: The deployment that produced this
    encrypted_content is currently unavailable (likely cooled down), and no
    deployment on the same encryption boundary is configured...
    Received Model Group=gpt-5.6-sol
    Available Model Group Fallbacks=['gpt-5.6-terra'] ...

根因（见 litellm/router_utils/pre_call_checks/encrypted_content_affinity_check.py）：
- 客户用 Responses API + store:false + include=["reasoning.encrypted_content"]（Codex típico）。
- 第一次请求落到 gpt-5.6-sol 的某个部署，litellm 把该部署的 model_id 编码进返回的
  encrypted_content（`litellm_enc:{meta};{cipher}`）。
- 加密的推理内容被 Azure 绑定在“产出它的那台资源”上 = 加密边界 (api_base, api_key)。
- 后续请求带着这段 encrypted_content 回来时，`encrypted_content_affinity` 预检会把它
  钉回原始部署。若原始部署正在 cooldown，且候选池里没有“同一 (api_base, api_key)”的对等部署，
  litellm 直接 fail-fast 抛 503（而不是把注定 400 的内容发给外部资源）。
- sol/terra/luna 是三台**不同的**资源（不同 api_base/api_key = 不同加密边界），
  所以 fallback 到 terra、luna 也各自 503 —— 于是级联失败，和客户日志一致。

本脚本不打真实 Azure：加密内容亲和性预检在发 HTTP 之前就抛错，因此可离线确定性复现。
跑：source .venv/bin/activate && python tests/test_encrypted_content_fallback.py
"""
from __future__ import annotations

import asyncio

from litellm import Router
from litellm.exceptions import ServiceUnavailableError
from litellm.responses.utils import ResponsesAPIRequestUtils

# 三台“不同资源” => 三个不同加密边界 (api_base, api_key)
BOUNDARIES = {
    "gpt-5.6-sol": ("https://sol-res.services.ai.azure.com/openai/v1", "key-sol"),
    "gpt-5.6-terra": ("https://terra-res.services.ai.azure.com/openai/v1", "key-terra"),
    "gpt-5.6-luna": ("https://luna-res.services.ai.azure.com/openai/v1", "key-luna"),
}

ORIGIN_MODEL_ID = "sol-deployment-1"  # 产出 encrypted_content 的那个部署


def build_router(*, cross_boundary: bool) -> Router:
    """cross_boundary=True 复现客户拓扑（三台独立资源）。
    cross_boundary=False 演示修复：三个 model 共享同一 (api_base, api_key)。"""
    model_list = []
    for name, (api_base, api_key) in BOUNDARIES.items():
        if not cross_boundary:
            api_base, api_key = BOUNDARIES["gpt-5.6-sol"]  # 全部落到同一加密边界
        model_list.append(
            {
                "model_name": name,
                "litellm_params": {
                    "model": f"openai/{name}",
                    "api_base": api_base,
                    "api_key": api_key,
                },
                "model_info": {"id": f"{name}-deployment-1"},
            }
        )
    # 让 sol 的部署 id 固定，便于把它编码进 encrypted_content
    model_list[0]["model_info"]["id"] = ORIGIN_MODEL_ID

    return Router(
        model_list=model_list,
        optional_pre_call_checks=["encrypted_content_affinity"],
        fallbacks=[
            {"gpt-5.6-sol": ["gpt-5.6-terra"]},
            {"gpt-5.6-terra": ["gpt-5.6-luna"]},
        ],
        num_retries=0,
    )


def followup_input_carrying_sol_encrypted_content() -> list:
    """构造客户的“第二轮”输入：带着 sol 产出的、已被 litellm 编码了 model_id 的 encrypted_content。"""
    wrapped = ResponsesAPIRequestUtils._wrap_encrypted_content_with_model_id(
        encrypted_content="ORIGINAL_AZURE_CIPHERTEXT_BLOB",
        model_id=ORIGIN_MODEL_ID,
    )
    return [
        {"type": "reasoning", "encrypted_content": wrapped, "summary": []},
        {"role": "user", "content": "continue"},
    ]


def cool_down_origin(router: Router) -> None:
    """把 sol 的部署打进 cooldown，模拟“部署暂时不可用（限流/冷却）”。"""
    router.cooldown_cache.add_deployment_to_cooldown(
        model_id=ORIGIN_MODEL_ID,
        original_exception=ServiceUnavailableError(
            message="origin down", llm_provider="openai", model="gpt-5.6-sol"
        ),
        exception_status=503,
        cooldown_time=60,
    )


async def reproduce(cross_boundary: bool) -> None:
    label = "客户拓扑：三台独立资源(不同加密边界)" if cross_boundary else "修复演示：三者同一加密边界"
    print(f"\n{'='*70}\n场景：{label}\n{'='*70}")

    router = build_router(cross_boundary=cross_boundary)
    cool_down_origin(router)
    request_input = followup_input_carrying_sol_encrypted_content()

    try:
        await router.aresponses(
            model="gpt-5.6-sol",
            input=request_input,
            store=False,
        )
        print("结果：请求成功路由（未复现 503）。")
        return
    except Exception as e:  # noqa: BLE001 - 复现脚本要抓所有异常看类型
        msg = str(e)
        print(f"结果：{type(e).__name__}")
        print(f"消息：{msg[:400]}")

    # 判定：整条 fallback 链是否全部被“加密边界不可用”挡住（= 客户的 503）。
    blocked_everywhere = msg.count("encryption boundary is configured") >= 1 and (
        "Cannot connect" not in msg and "InternalServerError" not in msg
    )
    if cross_boundary:
        if blocked_everywhere:
            print(">>> 已复现客户的 503：sol/terra/luna 分属不同加密边界，")
            print("    预检直接 fail-fast，级联 fallback 无一能接住 encrypted_content。")
        else:
            print("!!! 未按预期复现，请检查。")
    else:
        # 同一边界时，预检把请求放行到对等部署 terra —— 之所以最终仍报错，
        # 仅因为本脚本用的是假 host 无法建立连接（Cannot connect）。
        if "Cannot connect" in msg or "InternalServerError" in msg:
            print(">>> 修复生效：预检不再拦截，fallback 已真实尝试对等部署 terra")
            print("    （此处仅因假 host 连接失败；真实同资源部署会正常返回）。")
        else:
            print("!!! 修复演示结果异常，请检查。")


async def main() -> None:
    await reproduce(cross_boundary=True)
    await reproduce(cross_boundary=False)


if __name__ == "__main__":
    asyncio.run(main())
