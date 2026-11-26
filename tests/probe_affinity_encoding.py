#!/usr/bin/env python3
"""
探针：确认 litellm Router 在真实 Responses API 调用后，是否把 model_id
编码进了返回的 encrypted_content（litellm_enc: / encitem_ 标记）。
这是 encrypted_content_affinity 触发的前提。
"""
from __future__ import annotations
import asyncio
import json
import os

from litellm import Router

V1 = os.environ["AZURE_OPENAI_BASE_V1"]
KEY = os.environ["AZURE_OPENAI_API_KEY"]


def build_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gpt-5.6-sol",
                "litellm_params": {
                    "model": "openai/gpt-5.6-sol",
                    "api_base": V1,
                    "api_key": KEY,
                },
                "model_info": {"id": "sol-real-1"},
            }
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
    )


async def main() -> None:
    router = build_router()
    resp = await router.aresponses(
        model="gpt-5.6-sol",
        input="think then say hi",
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=32,
        reasoning={"effort": "low"},
    )
    d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    out = d.get("output", [])
    print("output types:", [i.get("type") for i in out])
    for i in out:
        enc = i.get("encrypted_content")
        iid = i.get("id")
        if enc:
            print(f"  reasoning id={iid!r}")
            print(f"  enc startswith litellm_enc: {str(enc).startswith('litellm_enc:')}")
            print(f"  id startswith encitem_:     {str(iid).startswith('encitem_')}")
            print(f"  enc[:80]={str(enc)[:80]}")


if __name__ == "__main__":
    asyncio.run(main())
