#!/usr/bin/env python3
"""
走【已配置的 litellm proxy】验证：gpt-5.6-sol 产出的 reasoning item
（带 encrypted_content）能否在调用 gpt-5.6-terra 时被成功引用。

不自建 Router —— 直接打你启动的 proxy（config.yaml，affinity 已 ON）。
sol/terra 是同一 Foundry、同一 endpoint、同一 key（同一加密边界）。

前提：proxy 已在 http://127.0.0.1:4000 跑起来（./start-bg.sh 或 ./start.sh）。

判定：
- turn1 请求 gpt-5.6-sol 拿到带 encrypted_content 的 reasoning item；
- turn2 请求 gpt-5.6-terra，input 带上这个 reasoning item；
- 返回 200 且无 invalid_encrypted_content => 跨部署引用成功；
- 用响应头 x-litellm-model-id 看真正服务的部署。

跑：source .venv/bin/activate && set -a; source .env; set +a && \
    python tests/test_proxy_cross_deployment_reasoning.py
"""
from __future__ import annotations

import os
import sys

import httpx

PROXY = os.environ.get("LITELLM_PROXY", "http://127.0.0.1:4000")
KEY = os.environ["LITELLM_MASTER_KEY"]
HEADERS = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

SOURCE_MODEL = "gpt-5.6-sol"
TARGET_MODEL = "gpt-5.6-terra"


def _post(payload: dict) -> httpx.Response:
    return httpx.post(f"{PROXY}/v1/responses", headers=HEADERS, json=payload, timeout=180)


def ensure_proxy_up() -> None:
    try:
        r = httpx.get(f"{PROXY}/health/liveliness", timeout=5)
        if r.status_code != 200:
            raise RuntimeError(f"health={r.status_code}")
    except Exception as e:  # noqa: BLE001
        print(f"❌ proxy 未就绪（{PROXY}）：{e}\n   先启动：./start-bg.sh 然后重跑本测试。")
        sys.exit(1)


def served_model_id(r: httpx.Response) -> str:
    return r.headers.get("x-litellm-model-id") or r.headers.get("x-litellm-model-api-base") or "?"


def get_reasoning_item(model: str, *, attempts: int = 6) -> dict:
    for i in range(attempts):
        r = _post({
            "model": model,
            "input": "think then say hi",
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": 32,
            "reasoning": {"effort": "low"},
        })
        r.raise_for_status()
        for item in r.json().get("output", []):
            if item.get("type") == "reasoning" and item.get("encrypted_content"):
                enc = item["encrypted_content"]
                print(f"  turn1 [{model}] 拿到 reasoning：served={served_model_id(r)} "
                      f"litellm_enc 前缀={str(enc).startswith('litellm_enc:')} enc_len={len(enc)}（第 {i+1} 次）")
                return item
    raise RuntimeError(f"{model}: {attempts} 次都没拿到带 encrypted_content 的 reasoning item")


def main() -> None:
    ensure_proxy_up()
    print(f"Proxy: {PROXY}")
    print(f"验证（走 proxy）：{SOURCE_MODEL} 的 reasoning 能否被 {TARGET_MODEL} 引用\n")

    print(f"Step 1: 请求 {SOURCE_MODEL} 取 reasoning item")
    reasoning = get_reasoning_item(SOURCE_MODEL)

    print(f"\nStep 2: 请求 {TARGET_MODEL}，input 带上 {SOURCE_MODEL} 的 reasoning")
    r = _post({
        "model": TARGET_MODEL,
        "input": [
            reasoning,
            {"role": "user", "content": "Using your earlier reasoning, reply with just: done."},
        ],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": 64,
        "reasoning": {"effort": "low"},
    })
    body = r.json()
    if r.status_code == 200:
        types = [i.get("type") for i in body.get("output", [])]
        print(f"  {SOURCE_MODEL}-reasoning -> {TARGET_MODEL}: HTTP 200 ✅ "
              f"served={served_model_id(r)} output_types={types}")
        print("  >>> ✅ 走 proxy 时，terra 成功引用了 sol 的 reasoning。")
    else:
        err = body.get("error", {})
        print(f"  {SOURCE_MODEL}-reasoning -> {TARGET_MODEL}: HTTP {r.status_code} ❌ "
              f"{err.get('code')}/{err.get('type')}: {str(err.get('message'))[:200]}")
        print("  >>> ❌ 引用失败。")


if __name__ == "__main__":
    main()
