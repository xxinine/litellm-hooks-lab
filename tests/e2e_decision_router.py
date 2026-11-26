"""End-to-end check of `model: auto` through a running LiteLLM proxy (real Azure calls).

    ./start.sh                      # or any proxy started with config.yaml
    .venv/bin/python tests/e2e_decision_router.py --base http://127.0.0.1:4000

Simulates a Codex-style Responses session (store=false, encrypted reasoning, tool loop) and a chat
completions stream, and prints the routing headers returned by the proxy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid

import httpx

TOOLS = [
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a file from the repository",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {"type": "custom", "name": "apply_patch", "description": "Apply a patch in the apply_patch format"},
]

FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def route_headers(r: httpx.Response) -> str:
    h = r.headers
    return (
        f"model={h.get('x-auto-router-model')} tier={h.get('x-auto-router-tier')} "
        f"reason={h.get('x-auto-router-reason')} decision_ms={h.get('x-auto-router-decision-ms')}"
    )


FAKE_FILE = (
    "def charge(order_id, amount):\n    order = db.get(order_id)\n    if not order.paid:\n"
    "        gateway.charge(amount)\n        order.paid = True\n        db.save(order)\n"
)


def answer_tool_calls(history: list, output: list) -> int:
    """Append fake results for every tool call in `output`; return how many were answered."""
    n = 0
    for item in output:
        if item.get("type") == "function_call":
            history.append({"type": "function_call_output", "call_id": item["call_id"], "output": FAKE_FILE})
            n += 1
        elif item.get("type") == "custom_tool_call":
            history.append({"type": "custom_tool_call_output", "call_id": item["call_id"], "output": "Patch applied."})
            n += 1
    return n


def _post(client: httpx.Client, url: str, body: dict) -> httpx.Response:
    for attempt in range(3):
        try:
            return client.post(url, json=body)
        except httpx.TransportError as exc:
            print("  transport error, retrying:", exc)
            time.sleep(2)
    raise SystemExit("proxy unreachable")


def responses(client: httpx.Client, base: str, body: dict) -> httpx.Response:
    """POST /v1/responses; on a cooldown 429 (all deployments cooling after a network blip) wait and retry once.

    The retry re-sends the same turn, so the router answers it from session state (`sticky:same_turn_retry`).
    """
    r = _post(client, f"{base}/v1/responses", body)
    if r.status_code == 429 and "No deployments available" in r.text:
        print("   429 cooldown (upstream network blip) -> waiting 32s and retrying once;", route_headers(r))
        time.sleep(32)
        r = _post(client, f"{base}/v1/responses", body)
        r.retried = True  # type: ignore[attr-defined]
    return r


def reason_is(r: httpx.Response, *expected: str) -> bool:
    reason = r.headers.get("x-auto-router-reason", "")
    if getattr(r, "retried", False) and reason == "sticky:same_turn_retry":
        return True
    return any(reason.startswith(e) for e in expected)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:4000")
    args = ap.parse_args()
    key = os.environ.get("LITELLM_MASTER_KEY")
    if not key:
        raise SystemExit("LITELLM_MASTER_KEY is not set (source .env)")
    client = httpx.Client(timeout=300, headers={"Authorization": f"Bearer {key}"})
    base = args.base.rstrip("/")

    print("1. /v1/models lists the auto aliases")
    models = {m["id"] for m in client.get(f"{base}/v1/models").json()["data"]}
    check({"auto", "auto-quality", "auto-economy", "auto-fast"} <= models, "auto aliases registered")

    print("2. trivial request -> light tier")
    t = time.time()
    r = responses(client, base, {"model": "auto", "input": "你好，简单介绍一下你自己（一句话）", "store": False,
                                     "prompt_cache_key": f"e2e-hello-{uuid.uuid4()}"})
    print("  ", r.status_code, route_headers(r), f"{time.time() - t:.1f}s")
    check(r.status_code == 200, "status 200")
    check(r.headers.get("x-auto-router-tier") == "light", "routed to light tier")

    print("3. Codex-style session: hard task with tools, tool loop stays on the same model")
    conv = f"e2e-{uuid.uuid4()}"
    history: list = [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "You are a coding agent. Use read_file before answering."}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>\n<cwd>/repo</cwd>\n</environment_context>"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": (
            "我们的订单服务在高并发下偶发重复扣款。请先用 read_file 读取 src/payment/charge.py，"
            "然后分析幂等性和并发竞争问题，给出跨 charge.py、queue.py、db.py 的修复方案。"
        )}]},
    ]
    base_body = {"model": "auto", "store": False, "include": ["reasoning.encrypted_content"], "tools": TOOLS,
                 "tool_choice": "auto", "prompt_cache_key": conv, "reasoning": {"effort": "medium", "summary": "auto"}}
    r = responses(client, base, {**base_body, "input": history})
    print("  ", r.status_code, route_headers(r))
    check(r.status_code == 200, "turn 1 status 200")
    first_model = r.headers.get("x-auto-router-model")
    check(r.headers.get("x-auto-router-tier") in ("strong", "frontier"), "hard task routed to strong/frontier")
    out = r.json().get("output", []) if r.status_code == 200 else []
    history += out
    if not answer_tool_calls(history, out):
        print("  (model answered without calling a tool; tool-loop check skipped)")
    loops = 0
    while history and history[-1].get("type", "").endswith("_output") and loops < 4:
        loops += 1
        r = responses(client, base, {**base_body, "input": history})
        print("  ", r.status_code, route_headers(r))
        check(r.status_code == 200, f"tool continuation #{loops} status 200 (encrypted reasoning round trip)")
        check(r.headers.get("x-auto-router-model") == first_model, f"tool continuation #{loops} sticks to {first_model}")
        check(reason_is(r, "sticky:tool_continuation"), f"tool continuation #{loops}: no decision call")
        out = r.json().get("output", []) if r.status_code == 200 else []
        history += out
        answer_tool_calls(history, out)
    if history[-1].get("type", "").endswith("_output"):
        # stop the agent loop so the next user turn starts from a clean state
        history.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "(analysis paused)"}]})

    print("4. same session, unrelated trivial question -> new task, may switch model (cross-model reasoning items)")
    history.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "顺便问一下，python 里怎么获取当前时间戳？一句话回答"}]})
    r = responses(client, base, {**base_body, "input": history})
    print("  ", r.status_code, route_headers(r))
    check(r.status_code == 200, "new-task turn status 200 with previous model's reasoning items")
    check(reason_is(r, "new_task"), "intent recognised as new task")
    out = r.json().get("output", []) if r.status_code == 200 else []
    history += out
    if answer_tool_calls(history, out):
        history.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "time.time()"}]})

    print("5. same session, user reports failure -> escalation")
    history.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "回到扣款问题：你的方案上线后还是偶发重复扣款，日志里看不出原因，请更深入地分析根因"}]})
    r = responses(client, base, {**base_body, "input": history, "tools": TOOLS, "tool_choice": "none"})
    print("  ", r.status_code, route_headers(r))
    check(r.status_code == 200, "escalation turn status 200")
    check(r.headers.get("x-auto-router-tier") in ("strong", "frontier"), "escalated back to strong/frontier")

    print("6. chat completions streaming via auto-fast")
    with client.stream("POST", f"{base}/v1/chat/completions", json={
        "model": "auto-fast", "stream": True, "user": f"e2e-{uuid.uuid4()}", "messages": [{"role": "user", "content": "Write a haiku about routers"}]
    }) as s:
        chunks = [line for line in s.iter_lines() if line.startswith("data:")]
        print("  ", s.status_code, route_headers(s), f"{len(chunks)} chunks")
        check(s.status_code == 200 and chunks and chunks[-1].strip() == "data: [DONE]", "stream completed")
        check(s.headers.get("x-auto-router-model") is not None, "routing headers on streaming response")

    print()
    print("FAILED:" if FAILURES else "ALL PASSED", *FAILURES, sep="\n  ")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
