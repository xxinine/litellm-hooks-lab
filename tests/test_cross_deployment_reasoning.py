#!/usr/bin/env python3
"""
验证：gpt-5.6-sol 产出的 reasoning item（带 encrypted_content），
在调用 gpt-5.6-terra 时能否被引用 / 被接受。

前提：sol 和 terra 是同一个 Foundry、同一个 endpoint、同一个 key
（= 同一个“加密边界”）。直连 Azure，不经过 litellm。

判定标准：
- 把 sol 的 reasoning item 塞进 terra 的 input，terra 返回 HTTP 200 且没有
  `invalid_encrypted_content` 之类的错误 => terra 成功引用了 sol 的加密推理内容。
- 反向对照：把 sol 的 reasoning item 里的 encrypted_content 篡改一位，terra 应报错，
  证明它确实在校验、而非无脑忽略。

跑：source .venv/bin/activate && set -a; source .env; set +a && \
    python tests/test_cross_deployment_reasoning.py
"""
from __future__ import annotations

import copy
import os

import httpx

V1 = os.environ["AZURE_OPENAI_BASE_V1"]
KEY = os.environ["AZURE_OPENAI_API_KEY"]
HEADERS = {"api-key": KEY, "Content-Type": "application/json"}

SOURCE_MODEL = "gpt-5.6-sol"
TARGET_MODEL = "gpt-5.6-terra"


def _post_responses(payload: dict) -> httpx.Response:
    return httpx.post(f"{V1}/responses", headers=HEADERS, json=payload, timeout=120)


def get_reasoning_item(model: str, *, attempts: int = 6) -> dict:
    """从 model 拿到一个带 encrypted_content 的 reasoning item。
    经验：max_output_tokens=32 + effort=low 能稳定触发 reasoning item；偶发拿不到就重试。"""
    for i in range(attempts):
        r = _post_responses(
            {
                "model": model,
                "input": "think then say hi",
                "store": False,
                "include": ["reasoning.encrypted_content"],
                "max_output_tokens": 32,
                "reasoning": {"effort": "low"},
            }
        )
        r.raise_for_status()
        for item in r.json().get("output", []):
            if item.get("type") == "reasoning" and item.get("encrypted_content"):
                print(f"  [{model}] 拿到 reasoning item：id={item.get('id')} "
                      f"enc_len={len(item['encrypted_content'])}（第 {i+1} 次尝试）")
                return item
    raise RuntimeError(f"{model}: {attempts} 次尝试都没拿到带 encrypted_content 的 reasoning item")


def call_with_reasoning(model: str, reasoning_item: dict) -> tuple[int, str, dict]:
    """把 reasoning_item 作为上一轮上下文，发给 model 续一轮。"""
    payload = {
        "model": model,
        "input": [
            reasoning_item,  # 上一轮 sol 的加密推理内容
            {"role": "user", "content": "Using your earlier reasoning, reply with just the number."},
        ],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": 64,
        "reasoning": {"effort": "low"},
    }
    r = _post_responses(payload)
    body = r.json()
    if r.status_code != 200:
        err = body.get("error", {})
        return r.status_code, f"{err.get('code')}/{err.get('type')}: {err.get('message')}", body
    types = [i.get("type") for i in body.get("output", [])]
    text = ""
    for i in body.get("output", []):
        if i.get("type") == "message":
            for c in i.get("content", []):
                text += c.get("text", "")
    return r.status_code, f"output types={types} text={text!r}", body


def main() -> None:
    print(f"Endpoint: {V1}")
    print(f"验证：{SOURCE_MODEL} 的 reasoning item 能否被 {TARGET_MODEL} 引用\n")

    print(f"Step 1: 从 {SOURCE_MODEL} 取一个带 encrypted_content 的 reasoning item")
    sol_reasoning = get_reasoning_item(SOURCE_MODEL)

    print(f"\nStep 2: 把它塞进 {TARGET_MODEL} 的 input，看是否被接受")
    code, msg, _ = call_with_reasoning(TARGET_MODEL, sol_reasoning)
    accepted = code == 200
    print(f"  {SOURCE_MODEL}-reasoning -> {TARGET_MODEL}: HTTP {code} | {msg[:200]}")
    print("  >>> " + ("✅ terra 成功引用了 sol 的 reasoning（跨部署、同 endpoint 可用）"
                       if accepted else "❌ terra 拒绝了 sol 的 reasoning"))

    print(f"\nStep 3: 反向对照——篡改 encrypted_content 一个字符，{TARGET_MODEL} 应当拒绝")
    tampered = copy.deepcopy(sol_reasoning)
    enc = tampered["encrypted_content"]
    # 翻转中间一个字符，破坏密文完整性
    mid = len(enc) // 2
    flipped = "B" if enc[mid] != "B" else "C"
    tampered["encrypted_content"] = enc[:mid] + flipped + enc[mid + 1 :]
    code2, msg2, _ = call_with_reasoning(TARGET_MODEL, tampered)
    print(f"  tampered-reasoning -> {TARGET_MODEL}: HTTP {code2} | {msg2[:200]}")
    rejected = code2 != 200
    print("  >>> " + ("✅ 篡改后被拒，证明 terra 确实在校验、且真的在引用密文"
                       if rejected else "⚠️ 篡改后仍 200（可能容错/忽略，需进一步确认）"))

    print("\n结论：")
    if accepted:
        print(f"  同一 Foundry 同一 endpoint 下，{SOURCE_MODEL} 的 reasoning item "
              f"可以被 {TARGET_MODEL} 引用（加密边界是 per-资源，不是 per-部署）。")
    else:
        print(f"  {TARGET_MODEL} 无法引用 {SOURCE_MODEL} 的 reasoning，加密边界是 per-部署。")


if __name__ == "__main__":
    main()
