#!/usr/bin/env python3
"""
真实资源实验（不经过 litellm，直接打 Azure）：
验证 gpt-5.6-sol 产出的 encrypted_content 送到 gpt-5.6-terra / -luna 会不会被拒。
这决定了“加密边界”到底是 per-deployment 还是 per-resource。

跑：source .venv/bin/activate && set -a; source .env; set +a && python tests/test_real_encrypted_content.py
"""
from __future__ import annotations
import json
import os
import httpx

V1 = os.environ["AZURE_OPENAI_BASE_V1"]
KEY = os.environ["AZURE_OPENAI_API_KEY"]
H = {"api-key": KEY, "Content-Type": "application/json"}


def first_turn(model: str) -> list:
    """第一轮：拿到带 encrypted_content 的 reasoning item。
    经验证：max_output_tokens=32 + effort=low 能稳定触发一个带 encrypted_content 的 reasoning item。"""
    r = httpx.post(
        f"{V1}/responses",
        headers=H,
        json={
            "model": model,
            "input": "think then say hi",
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": 32,
            "reasoning": {"effort": "low"},
        },
        timeout=120,
    )
    r.raise_for_status()
    out = r.json()["output"]
    reasoning_items = [i for i in out if i.get("type") == "reasoning" and i.get("encrypted_content")]
    print(f"  [{model}] first turn ok; reasoning items with enc: {len(reasoning_items)}"
          f" (enc_len={len(reasoning_items[0]['encrypted_content']) if reasoning_items else 0})")
    # 只回传 reasoning item（带 encrypted_content）+ 一个新的 user turn
    followup = list(reasoning_items) + [
        {"role": "user", "content": "now say the word done."}
    ]
    return followup


def second_turn(model: str, followup_input: list) -> tuple[int, str]:
    """第二轮：把上一轮的 encrypted_content 送到 model，看是否被拒。"""
    r = httpx.post(
        f"{V1}/responses",
        headers=H,
        json={
            "model": model,
            "input": followup_input,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": 64,
            "reasoning": {"effort": "low"},
        },
        timeout=120,
    )
    body = r.json()
    if r.status_code != 200:
        err = body.get("error", {})
        return r.status_code, f"{err.get('code')}/{err.get('type')}: {err.get('message')}"
    return r.status_code, "OK (accepted the encrypted_content)"


def main() -> None:
    print("Step 1: gpt-5.6-sol 产出 encrypted_content")
    followup = first_turn("gpt-5.6-sol")

    print("\nStep 2: 把 sol 的 encrypted_content 分别送给不同部署")
    for target in ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"]:
        code, msg = second_turn(target, followup)
        tag = "同一部署" if target == "gpt-5.6-sol" else "跨部署(同资源)"
        print(f"  sol-enc -> {target:16s} [{tag}] HTTP {code} | {msg[:160]}")


if __name__ == "__main__":
    main()
