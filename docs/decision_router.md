# Microsoft-Decision-1.1 auto 路由

客户端把 `model` 设为 `auto`，LiteLLM proxy 就会在每个用户回合用 Foundry 上的 `Microsoft-Decision-1.1`（deployment `Decision-1.1`）选出档位、模型和 reasoning effort，再改写请求转发。Codex 中只要把 `model` 设为 `auto` 即可使用。

## 1. 整体流程

```
client (model=auto) ──► LiteLLM proxy
                         │ async_pre_call_hook (decision_router_hook)
                         │  1. 归一化请求（Responses / Chat / Anthropic）+ 过滤 harness 注入
                         │  2. 判断：新用户回合？工具循环续跑？确认语？重试？
                         │  3. 只在新回合构造 ~2K token 的精简 state，调 Decision（一次请求问 3 个问题）
                         │  4. 策略融合：偏好阈值 + 多轮规则 + cache 经济性 + 负载/上下文窗口
                         │  5. 改写 model 和 reasoning.effort，写入元数据、响应头、JSONL 日志
                         ▼
                      Router ──► azure/<选中的模型>（fallback / 冷却 / 加密亲和照常生效）
```

相关文件：

| 文件 | 作用 |
|---|---|
| [decision_router.yaml](../decision_router.yaml) | 档位、候选模型、价格、偏好、切换阈值、state 预算 |
| [decision_router_hook.py](../decision_router_hook.py) | LiteLLM callback 入口（config.yaml `litellm_settings.callbacks`） |
| [decision_router/context.py](../decision_router/context.py) | 请求归一化、harness 过滤、会话识别、精简 state |
| [decision_router/decision_client.py](../decision_router/decision_client.py) | `systemone` API 客户端：连接复用、token 预取、重试、熔断 |
| [decision_router/policy.py](../decision_router/policy.py) | 纯函数策略（可单测） |
| [decision_router/health.py](../decision_router/health.py) | 负载感知：LiteLLM 冷却状态 + 近期失败率 + 延迟 EWMA |
| [decision_router/hook.py](../decision_router/hook.py) | 组装以上部分；成功/失败事件回流健康统计 |

## 2. Decision-1.1 的用法

Decision-1.1 不是聊天模型，调用的是 `POST {AZURE_OPENAI_BASE}/providers/microsoft/v1/systemone`，输入 `state` 和若干带类型的问题，返回各选项的概率。认证复用 `az login` 的 Entra ID token。每个新用户回合只发**一次**请求，包含三个问题：

| 问题 | 类型 | 用途 |
|---|---|---|
| `tier` | choice（light / standard / strong / frontier，选项说明即 yaml 中的 `description`） | 当前请求需要的最低档位，返回完整概率分布 |
| `intent` | choice（continue / new_task / chitchat） | 结合历史判断：延续/指代/省略、意图切换还是闲聊 |
| `escalate` | noul | 用户是否反馈"上次不对 / 还是不行 / 再深入一点" |

单轮请求（没有历史）只问 `tier`。

## 3. 三个核心问题怎么处理

### 3.1 准确率、成本、时延

- **按概率而非 argmax 选档**：取"累计概率首次达到阈值"的最低档。阈值由偏好决定：quality 0.9、balanced 0.7、economy 0.5、speed 0.55。模型拿不准时，quality 偏好会自动往上走。
- **reasoning effort 也由路由决定**：档位默认 effort（light=low、standard/strong=medium、frontier=high），quality 偏好上调一级，speed 偏好下调一级。同一模型调 effort 本身就是有效的质量/成本/时延旋钮。
- **用户偏好的来源**（优先级从高到低）：请求头 `x-auto-router-preference`；别名 `auto-quality` / `auto-economy` / `auto-fast`；metadata `auto_router_preference`；客户端的 reasoning effort（Codex 里 low=省钱，medium=均衡，high/xhigh=质量）。也可以用 `x-auto-router-tier: strong` 直接指定档位。
- **服务负载**：跳过 LiteLLM 冷却中的部署，以及 120 秒窗口内 429/5xx 失败率 ≥50% 的模型组（400 类错误不计）。同档候选依次顺延，整档不可用时先往上、再往下找。speed 偏好在同档内优先选观测延迟最低的。选定后，config.yaml 中的同档 fallback 仍负责运行时兜底。
- **控制路由本身的开销**：
  - Agent 的工具循环续跑（最后一项是 tool output）**不调用 Decision**，直接沿用会话模型，额外开销约 0.5ms。Codex 一个回合通常有多次上游请求，大部分都走这条路径。
  - 确认、继续、致谢类短消息（`继续`、`ok`、`谢谢`…）和同一回合的重试都直接粘滞。
  - 一次请求问三个问题；state 控制在约 2K token；连接复用；启动时后台预取 Entra token；相同 state 的结果缓存 15 分钟。
  - 连接保温：新建 TLS 连接约 1–1.5s，热连接约 0.45s。最近 30 分钟内有请求时，每 60s 向 endpoint 发一次免费 GET 保持连接（实测空闲 170s 后仍为 470ms）。proxy 启动后的第一次决策仍需约 1.6s。
  - 实测 Decision 时延 p50 约 440ms。Decision-1.1 按输入 token 计费，约 $0.042/1M，每次决策约 400–1800 token，成本可以忽略。
  - 超时预算 4 秒（含一次重试），连续 3 次失败后熔断 60 秒。Decision 不可用时，有会话就沿用当前模型，没有就用 `default_tier`，**不会让用户请求失败**。hook 自身出现任何异常也会退回默认模型。

### 3.2 多轮对话与模型切换

会话识别：优先用 `session_id` / `x-session-id` / `conversation_id` 等请求头、`prompt_cache_key`，或 metadata 里的 `session_id`；都没有时，用"首条真实用户消息 + system 开头"的指纹。会话键还包含 API key 和别名。proxy 重启后，可以从 LiteLLM 编码在加密 reasoning item id 里的部署 id 反推出上一轮的模型，恢复会话。

| 情况 | 策略 |
|---|---|
| 工具循环续跑 | 粘滞，不调用 Decision |
| `intent=continue`（延续、指代、省略、回答助手的问题） | **不降级**；只有高于当前档的概率质量 ≥0.5 时才升级 |
| `escalate ≥ 0.6` | 至少升一档（"还是不行，再深入查"） |
| `intent=chitchat` | 保持当前模型（为一句"谢谢"切模型只会丢 cache） |
| `intent=new_task`（P≥0.6） | 自由选档；但**降级要先算 cache 经济账** |

**cache 经济账**：设 T 为上下文 token、K 为一个回合的请求数（默认 6）、O 为每次输出（默认 600）。
留在当前模型的成本 = `K·T·cached_cur + K·O·out_cur`；切换的成本 = `T·in_new`（首个请求 cache 失效）`+ (K−1)·T·cached_new + K·O·out_new`。
只有切换至少省 25% 时才降级。上下文越长、两档价差越小，越倾向于留在原模型。价格取自 litellm 价格表（当前候选都在表中），也可以在 yaml 的 `prices` 中覆盖。

**加密 reasoning 与资源边界**（实测）：
- 同一个 Foundry 资源上，不同 GPT 模型互相接受对方的 `encrypted_content`（双向）；
- 跨资源一律 400："Encrypted content could not be decrypted or parsed"（ai-foundry-xs ↔ ms-foundry-wus-xs，三个方向都测过）。

候选分布在两个资源上，所以 hook 每次改写请求后，都会逐条检查 `input` 里的 reasoning 条目：LiteLLM 在条目 id 中编码了来源部署，来源资源与目标模型不同的条目会被整条删除；同资源的条目、消息、工具调用和工具输出都保留。无法解析来源的条目，只在会话从另一个资源的模型切换过来时才删除。删除的代价是新模型看不到旧资源上的隐藏推理，由于切换只发生在用户回合边界，这部分推理对新回合价值有限。实测 gpt-6.2-sol(wus) → gpt-6-luna(xs) → gpt-6.2-astra(wus) 这样来回切换，每一轮都返回 200，并且带工具调用历史也正常。

运行时 fallback（config.yaml `router_settings.fallbacks`）只在同一资源内互备，因为 `encrypted_content_failover` 会拒绝把带加密历史的请求 fallback 到另一个资源的其他模型组。

### 3.3 超长上下文

Decision-1.1 的窗口是 32K，Agent 会话动辄几十万 token。state 只保留与"当前请求需要多强的模型"相关的信息：

- 当前请求：harness 块去掉后，截取头 65% + 尾 35%，上限 2600 字符；
- 最近 4 条更早的用户请求（各 ≤400 字符，越新越优先），用来消解指代；
- 上一条助手回复的摘录（≤500 字符，偏重结尾，因为提问和方案编号通常在结尾）；
- 统计信息：用户回合数、工具调用数、最近用过的工具、近似上下文大小、最近失败的工具结果数，以及一段错误摘录；
- **丢弃**：system/developer 指令、AGENTS.md、`<environment_context>`、`<turn_aborted>`、`<system-reminder>` 等 harness 注入，以及工具输出正文。对于 Codex 桌面端的 `## My request for Codex:`，只取标记之后的内容。

实测：约 197 万字符（约 52 万 token）的会话，state 约 2.4K 字符（1775 token），构造耗时 16ms，Decision 时延 441ms。上下文大小还会参与选模：候选的 `context_window × 0.85` 放不下当前上下文时会被跳过（当前候选都是 922K）。

## 4. 实测结果（2026-11-26）

- `tests/eval_decision_router.py`：29 个人工标注用例（中英文，单轮和多轮，含指代、省略、意图切换、升级诉求）。**档位准确率 29/29，意图准确率 10/10**，Decision 时延 p50 438ms。
- `tests/e2e_decision_router.py`：经由真实 proxy 全部通过。打招呼走 light；并发扣款排查走 strong(gpt-6.2-sol, wus)，2 次工具续跑全部粘滞；同会话插问简单问题被识别为新任务并降级到 gpt-6-luna(xs)，跨资源时自动删除了 1 条 wus 的 reasoning；"上线后还是重复扣款"升级到 frontier(gpt-6.2-astra)；Chat Completions 流式 + auto-fast 正常。
- 真实 Codex CLI 0.154（`codex exec`，model=auto）：首轮 terra（Decision 439ms），工具循环粘滞（0.5ms）；`resume` 跟进识别为 continue 并保持模型；"谢谢"识别为 chitchat 并保持模型。

## 5. 运维

```bash
# 离线单测（不联网）
.venv/bin/python -m unittest tests/test_decision_router.py -v
# Decision 实时评测（需 az login；不调用任何 LLM）
set -a; source .env; set +a; .venv/bin/python tests/eval_decision_router.py --policy
# 端到端（需 proxy 运行）
.venv/bin/python tests/e2e_decision_router.py --base http://127.0.0.1:4000
# 路由日志统计
.venv/bin/python scripts/decision_router_report.py --since 2026-11-27
```

- 每个请求在 `logs/decision_router.jsonl` 留一条记录：档位概率、意图、escalate、原因、Decision 时延、上下文大小、是否切换。默认**不记录消息正文**；需要调试时设 `log_state_preview: true`。
- 响应头：`x-auto-router-model`、`x-auto-router-tier`、`x-auto-router-reason`、`x-auto-router-decision-ms`。
- 会话状态存在进程内存中（proxy 以 `--num_workers 1` 运行）。多 worker 或多实例时会话不共享，最坏情况是多一次 Decision 调用，或者沿用 reasoning 推断出的模型。
- 调整档位说明（`tiers[].description`）后，请重跑 `tests/eval_decision_router.py`。措辞会直接影响 Decision 的判断。

## 6. 已知限制

- 档位说明和阈值是用 29 个用例校准的，还应该用真实流量的日志持续复核（可用 `log_state_preview` 抽样）。
- light、standard 档各只有一个候选，整档不可用时会改用相邻档位。
- `/v1/messages`（Anthropic 格式）只负责选模型，不改写 effort。候选池都是 GPT 部署，Claude Code 这类客户端经 litellm 转换后的兼容性未验证。
- Decision 只在回合边界做判断；一个回合内部（例如工具循环中途发现任务比预想的难）不会升级。下一条用户消息、或 escalate 信号会触发升级。
