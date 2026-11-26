#!/usr/bin/env python3
"""
直连 Azure / Foundry 测 gpt-6-astra，不经过 litellm proxy。
用来判断到底是 Azure 侧不通，还是 litellm 适配问题。
跑：source .venv/bin/activate && python tests/test_direct.py
"""
from __future__ import annotations
import json
import os
import sys
import httpx
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

BASE_V1 = os.environ["AZURE_OPENAI_BASE_V1"].rstrip("/")
BASE = os.environ["AZURE_OPENAI_BASE"].rstrip("/")
API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
DEPLOYMENT = "gpt-6-astra"
SCOPE = os.environ.get("AZURE_SCOPE", "https://cognitiveservices.azure.com/.default")
TOKEN = DefaultAzureCredential().get_token(SCOPE).token
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}

MESSAGES = [{"role": "user", "content": "ping. answer with 'pong' only."}]


def _print(title: str, r: httpx.Response) -> None:
    print(f"\n=== {title} ===")
    print(f"status: {r.status_code}")
    try:
        body = r.json()
    except Exception:
        body = r.text
    print(json.dumps(body, ensure_ascii=False, indent=2)[:2000])


def via_v1_chat() -> None:
    """OpenAI 兼容 v1 surface: /openai/v1/chat/completions"""
    url = f"{BASE_V1}/chat/completions?api-version=preview"
    r = httpx.post(
        url,
        headers=HEADERS,
        json={"model": DEPLOYMENT, "messages": MESSAGES, "max_completion_tokens": 32},
        timeout=120,
    )
    _print("Foundry v1 /chat/completions (Entra ID)", r)


def via_v1_responses() -> None:
    """Responses API on v1 surface"""
    url = f"{BASE_V1}/responses?api-version=preview"
    r = httpx.post(
        url,
        headers=HEADERS,
        json={"model": DEPLOYMENT, "input": "ping. answer with 'pong' only.", "max_output_tokens": 32},
        timeout=120,
    )
    _print("Foundry v1 /responses", r)


def via_classic_aoai() -> None:
    """传统 /openai/deployments/{dep}/chat/completions?api-version=..."""
    url = f"{BASE}/openai/deployments/{DEPLOYMENT}/chat/completions?api-version={API_VERSION}"
    r = httpx.post(
        url,
        headers=HEADERS,
        json={"messages": MESSAGES, "max_completion_tokens": 32},
        timeout=120,
    )
    _print(f"Classic AOAI /openai/deployments/{DEPLOYMENT}/chat/completions", r)


def list_models() -> None:
    url = f"{BASE_V1}/models?api-version=preview"
    r = httpx.get(url, headers=HEADERS, timeout=30)
    _print("Foundry v1 /models", r)


if __name__ == "__main__":
    try:
        list_models()
    except Exception as e:
        print(f"list_models failed: {e}", file=sys.stderr)
    try:
        via_v1_chat()
    except Exception as e:
        print(f"v1 chat failed: {e}", file=sys.stderr)
    try:
        via_v1_responses()
    except Exception as e:
        print(f"v1 responses failed: {e}", file=sys.stderr)
    try:
        via_classic_aoai()
    except Exception as e:
        print(f"classic aoai failed: {e}", file=sys.stderr)
