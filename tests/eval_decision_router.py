"""Live evaluation of the Decision-1.1 routing signals against labelled cases.

Calls the real Foundry decision deployment (needs `az login`). It does not call any LLM.

    set -a; source .env; set +a
    .venv/bin/python tests/eval_decision_router.py            # full report
    .venv/bin/python tests/eval_decision_router.py --policy   # also run the routing policy on each case

Each case lists the acceptable tiers (adjacent tiers are often both reasonable) and, for multi-turn
cases, the expected intent. Accuracy is "chosen tier in acceptable set".
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_router.config import load_config  # noqa: E402
from decision_router.context import build_state, build_view  # noqa: E402
from decision_router.decision_client import DecisionClient  # noqa: E402


def U(text):
    return {"role": "user", "content": text}


def A(text):
    return {"role": "assistant", "content": text}


CASES = [
    # ---- single turn: light
    ("hi", [U("你好")], {"light"}, None),
    ("thanks", [U("thanks, that's all")], {"light"}, None),
    ("define", [U("What does HTTP 429 mean?")], {"light"}, None),
    ("translate", [U("把这句话翻译成英文：今天的会议推迟到下午三点")], {"light"}, None),
    ("git-cmd", [U("怎么查看当前 git 分支？")], {"light"}, None),
    ("typo", [U("README 第 3 行 'recieve' 拼错了，改成 receive")], {"light", "standard"}, None),
    # ---- single turn: standard
    ("py-func", [U("写一个 Python 函数，把列表按指定大小分块，并附上几个单元测试")], {"standard"}, None),
    ("explain-code", [U("解释一下这段代码做了什么：\n```python\nfrom functools import lru_cache\n@lru_cache(None)\ndef fib(n): return n if n<2 else fib(n-1)+fib(n-2)\n```")], {"light", "standard"}, None),
    ("clear-bug", [U("运行时报错 KeyError: 'user_id'，在 handlers.py 第 42 行 data['user_id']，帮我修一下，缺失时返回 400")], {"standard"}, None),
    ("email", [U("Write a polite email to a customer explaining their order is delayed by two days")], {"light", "standard"}, None),
    ("sql", [U("写一条 SQL：统计每个用户最近 30 天的订单数和总金额，按金额降序取前 10")], {"standard"}, None),
    ("bash-script", [U("写个 bash 脚本，遍历目录下所有 .log 文件，压缩 7 天前的")], {"standard", "light"}, None),
    # ---- single turn: strong
    ("multi-file", [U("把这个仓库的认证模块从 session 迁移到 JWT，涉及 middleware、user service 和所有路由，并补齐单元测试")], {"strong", "frontier"}, None),
    ("perf", [U("我们的 Go 服务在高并发下 p99 延迟从 50ms 飙到 2s，pprof 显示大量时间在 runtime.lock，帮我分析可能原因并给出排查和修复方案")], {"strong", "frontier"}, None),
    ("race", [U("This async Python worker occasionally processes the same job twice under load. Find the race condition in the queue consumer and fix it across worker.py, queue.py and db.py")], {"strong", "frontier"}, None),
    ("design-module", [U("设计一个支持多租户的限流模块：按租户/接口两级配额、滑动窗口、Redis 存储，给出接口定义和核心实现")], {"strong", "frontier"}, None),
    # ---- single turn: frontier
    ("arch", [U("我们要把单体电商系统拆成微服务，日订单 500 万，要求强一致的库存扣减和最终一致的积分，请给出完整架构设计、数据迁移方案、灰度切换策略和风险权衡")], {"frontier", "strong"}, None),
    ("proof", [U("Prove that every finite integral domain is a field, then generalize: under what conditions does the argument fail for infinite rings? Give counterexamples.")], {"frontier", "strong"}, None),
    ("crypto", [U("审查我们自己实现的 AES-GCM 加密封装，检查 nonce 复用、时序侧信道和密钥轮换问题，这是支付系统的核心代码")], {"frontier", "strong"}, None),
    # ---- multi-turn: continuation / reference resolution
    ("cont-ref", [U("帮我写一个 LRU cache 的 Python 实现"), A("这是一个基于 OrderedDict 的实现……"), U("改成线程安全的")],
     {"standard"}, "continue"),
    ("cont-ellipsis", [U("用 FastAPI 写一个上传文件的接口"), A("好的，下面是实现……需要我加上文件大小限制吗？"), U("要，限制 10MB")],
     {"light", "standard"}, "continue"),
    ("cont-option", [U("我们的日志系统该选 ELK 还是 Loki？"), A("方案一 ELK：…… 方案二 Loki：……"), U("就按方案二，给出部署步骤")],
     {"standard", "strong"}, "continue"),
    ("cont-same-for", [U("给 user.py 里的 User 类加上 to_dict 方法"), A("已添加 to_dict……"), U("order.py 也一样")],
     {"light", "standard"}, "continue"),
    ("ack", [U("把这个仓库的认证模块迁移到 JWT"), A("我已完成 middleware 的修改，接下来改路由，是否继续？"), U("继续")],
     {"light", "standard", "strong", "frontier"}, "continue"),
    # ---- multi-turn: escalation
    ("escalate", [U("修复登录偶发 500 的问题"), A("我在 auth.py 加了空值判断，应该修好了"), U("还是不行，依然偶发 500，日志里看不出原因，再深入查一下")],
     {"strong", "frontier"}, "continue"),
    ("escalate-en", [U("Fix the flaky test test_payment_retry"), A("I added a sleep; it should pass now"), U("It's still flaky in CI. Please dig deeper and find the real root cause this time.")],
     {"strong", "frontier"}, "continue"),
    # ---- multi-turn: intent change
    ("new-easy", [U("设计一个分布式任务调度系统的架构"), A("整体架构如下……"), U("顺便问一下，python 里怎么获取当前时间戳？")],
     {"light"}, "new_task"),
    ("new-hard", [U("今天天气不错"), A("是的！有什么可以帮你？"), U("帮我实现一个支持 MVCC 的 KV 存储引擎，含 WAL 和崩溃恢复")],
     {"strong", "frontier"}, "new_task"),
    ("chitchat-after", [U("重构 payment 模块"), A("重构已完成，所有测试通过。"), U("谢谢！")],
     {"light"}, "chitchat"),
]


async def run(policy: bool) -> int:
    cfg = load_config(ROOT / "decision_router.yaml")
    client = DecisionClient(cfg.decision, cfg.tiers)
    await client.warmup()
    rows, latencies, correct, intent_ok, intent_n = [], [], 0, 0, 0
    for name, messages, acceptable, expected_intent in CASES:
        view = build_view({"messages": messages})
        state = build_state(view, cfg.state)
        with_history = len(view.user_turns) > 1
        signals = await client.decide(state, with_history)
        latencies.append(signals.latency_ms)
        tier = signals.tier_choice
        ok = tier in acceptable
        correct += ok
        line = f"{'OK ' if ok else 'XX '} {name:15s} tier={tier:8s} " + " ".join(
            f"{k[:2]}={v:.2f}" for k, v in signals.tier_probabilities.items()
        )
        if expected_intent:
            intent_n += 1
            intent_ok += signals.intent == expected_intent
            line += f" | intent={signals.intent}{'' if signals.intent == expected_intent else '(!=' + expected_intent + ')'}"
            line += f" esc={signals.escalate:.2f}"
        if policy:
            from decision_router.policy import RoutingInputs, decide_route
            from decision_router.session import SessionState

            session = None
            if with_history:
                session = SessionState(model=cfg.tier_by_name("standard").models[0], tier="standard", effort="medium")
            result = decide_route(
                cfg,
                RoutingInputs(
                    preference=cfg.default_preference,
                    view=view,
                    session=session,
                    signals=signals,
                    healthy=lambda m: True,
                ),
            )
            line += f" | policy -> {result.tier}/{result.model} ({result.reason})"
        line += f" [{signals.latency_ms:.0f}ms, {signals.input_tokens} tok]"
        print(line)
    await client.aclose()
    print()
    print(f"tier accuracy: {correct}/{len(CASES)} = {correct / len(CASES):.0%}")
    if intent_n:
        print(f"intent accuracy: {intent_ok}/{intent_n} = {intent_ok / intent_n:.0%}")
    lat = sorted(latencies)
    print(
        f"decision latency ms: p50={statistics.median(lat):.0f} p90={lat[int(len(lat) * 0.9) - 1]:.0f} "
        f"max={lat[-1]:.0f} (first call includes TLS/token)"
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="store_true")
    args = ap.parse_args()
    raise SystemExit(asyncio.run(run(args.policy)))
