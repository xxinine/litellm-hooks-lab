#!/usr/bin/env python3
"""
通过本地 litellm proxy 测全部已配置模型。
跑：source .venv/bin/activate && python tests/test_proxy.py
前提：litellm --config config.yaml --port 4000 已起。
"""
from __future__ import annotations
import json
import os
import sys
import httpx
from dotenv import load_dotenv

load_dotenv()

PROXY = os.environ.get("LITELLM_PROXY", "http://127.0.0.1:4000")
KEY = os.environ["LITELLM_MASTER_KEY"]

MESSAGES = [{"role": "user", "content": "ping. answer with the single word 'pong'."}]


def _print(title: str, r: httpx.Response) -> None:
    print(f"\n=== {title} ===")
    print(f"status: {r.status_code}")
    try:
        body = r.json()
    except Exception:
        body = r.text
    print(json.dumps(body, ensure_ascii=False, indent=2)[:2000])


def call(model: str, *, use_responses: bool = False) -> None:
    if use_responses:
        url = f"{PROXY}/v1/responses"
        payload = {"model": model, "input": "ping. answer with 'pong' only.", "max_output_tokens": 32}
    else:
        url = f"{PROXY}/v1/chat/completions"
        payload = {"model": model, "messages": MESSAGES, "max_tokens": 32}
    r = httpx.post(
        url,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        json=payload,
        timeout=180,
    )
    _print(f"proxy -> {model} ({'responses' if use_responses else 'chat'})", r)


def list_models() -> None:
    r = httpx.get(f"{PROXY}/v1/models", headers={"Authorization": f"Bearer {KEY}"}, timeout=10)
    _print("proxy /v1/models", r)


if __name__ == "__main__":
    list_models()
    for m in ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-astra"]:
        try:
            call(m)
        except Exception as e:
            print(f"{m} failed: {e}", file=sys.stderr)
