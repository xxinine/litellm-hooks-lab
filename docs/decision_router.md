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

## 3. 路由策略详解

每个上游请求进入 proxy 后都按下面 6 步处理：
- 第①②步：确定偏好，判断要不要问 Decision、问哪些问题；
- 第③④步：确定**目标档位**；
- 第⑤步：在档位内选出**具体模型**；
- 第⑥步：确定 **reasoning effort**。

策略逻辑都在 [policy.py](../decision_router/policy.py) 的 `decide_route()` 中。它是纯函数，可以单独测试。

```
请求 ─► ① 解析偏好 / 是否指定档位
     ─► ② 需要调用 Decision 吗？ ──否──► 沿用会话档位（没有会话时用 default_tier）──┐
             │是                                                                      │
             ▼                                                                        │
        ③ 档位概率 + 偏好阈值 ─► 基础档位 base                                         │
             ▼                                                                        │
        ④ 多轮调整（chitchat / new_task / 延续 / escalate）─► 目标档位 target ◄────────┘
             ▼
        ⑤ 档位内选模型（会话模型优先，跳过不健康和上下文放不下的）─► model
             ▼
        ⑥ effort = 档位默认 effort ± 偏好偏移
```

### 3.1 第①步：偏好与指定档位

偏好决定两件事：第③步用的累计概率阈值，以及第⑥步的 effort 偏移。

| 偏好 | 累计阈值 | effort 偏移 | 其他 |
|---|---|---|---|
| quality | 0.9 | +1 | |
| balanced（默认） | 0.7 | 0 | |
| speed | 0.55 | −1 | 同档内优先选延迟低的模型 |
| economy | 0.5 | 0 | |

偏好来源按以下顺序查找，先找到的生效：

1. 请求头 `x-auto-router-preference: quality|balanced|economy|speed`；
2. 模型别名：`auto-quality`、`auto-economy`、`auto-fast`（即 speed）。`auto` 不带偏好，继续往下查找；
3. metadata 中的 `auto_router_preference`；
4. 客户端传来的 reasoning effort：minimal/low → economy，medium → balanced，high/xhigh → quality。所以在 Codex 里用 `/model` 选择 effort，实际上是在选偏好。真正发给上游的 effort 由第⑥步重新计算；
5. 以上都没有时用 balanced。

请求头 `x-auto-router-tier: strong` 可以**直接指定档位**。这时跳过 Decision 和第③④步，但第⑤⑥步照常执行：仍会避开不健康的模型，也仍按偏好调整 effort。reason 为 `pinned_by_client`。

### 3.2 第②步：会话识别，以及要不要调用 Decision

**会话识别**：按以下顺序确定会话：
1. 请求头 `session_id`、`x-session-id`、`conversation_id` 等，或者 `prompt_cache_key`、metadata 中的 `session_id`；
2. 以上都没有时，用"首条真实用户消息 + system 开头"生成指纹。

会话键还包含 API key 和别名，所以从 `auto` 换成 `auto-quality` 会算作新会话。每个会话在内存中记录当前模型、档位、上次路由时的用户消息哈希和用户回合数，6 小时后过期。如果 proxy 重启导致会话丢失，hook 会从 LiteLLM 编码在加密 reasoning item id 中的部署 id 反推出上一轮的模型，恢复会话。

**要不要调用 Decision**：Agent 的一个用户回合通常会产生多次上游请求，因为每次工具调用之后客户端都要再请求一次。只有真正的新用户回合才值得重新判断。hook 按下表顺序检查，命中任意一条就**不调用 Decision**：

| 顺序 | 条件 | skip 值 |
|---|---|---|
| 1 | 带了 `x-auto-router-tier` | `pinned` |
| 2 | 有会话，且最后一项不是用户消息（比如工具输出） | `tool_continuation` |
| 3 | 有会话，用户消息与上次路由时相同，用户回合数也没变（客户端重试） | `same_turn_retry` |
| 4 | 有会话，且消息是"继续""ok""谢谢"这类确认语（yaml `continuation_phrases`；匹配时忽略结尾标点，带图片的不算） | `ack` |
| 5 | 找不到用户文本 | `no_user_text` |
| 6 | Decision 处于熔断中 | `circuit_open` |

不调用 Decision 时（Decision 调用失败或超时也一样，skip 为 `decision_error`）：
- **有会话**：目标档位就是会话当前的档位，reason 为 `sticky:<skip>`。第⑤步会把会话当前的模型排在第一位，所以模型通常不变；
- **没有会话**：使用 `default_tier`（standard），reason 为 `default:<skip>`。

需要调用 Decision 时，问哪些问题取决于有没有历史：用户回合数大于 1 或者已有会话时，同时问 `tier`、`intent`、`escalate` 三个问题；否则只问 `tier`。state 相同的请求，结果会缓存 15 分钟。

### 3.3 第③步：基础档位（累计概率阈值）

Decision 对 `tier` 问题返回 light、standard、strong、frontier 四档各自的概率。路由**不直接取概率最高的档**，而是从最便宜的档开始累加概率，取累计值第一次达到偏好阈值的那一档。这相当于问："有多大把握说这一档就够用了？"

例如 Decision 返回 light 0.30、standard 0.30、strong 0.25、frontier 0.15：

| 档位 | 概率 | 累计 | economy (0.5) | speed (0.55) | balanced (0.7) | quality (0.9) |
|---|---|---|---|---|---|---|
| light | 0.30 | 0.30 | | | | |
| standard | 0.30 | 0.60 | ✔ | ✔ | | |
| strong | 0.25 | 0.85 | | | ✔ | |
| frontier | 0.15 | 1.00 | | | | ✔ |

这里概率最高的是 light 和 standard（并列），说明 Decision 并没有把握。balanced 会选 strong，quality 会选 frontier。Decision 越拿不准，概率越分散，选出的档位就越高；Decision 很有把握时（例如 light 0.95），四种偏好选出的档位相同。

这一步的结果记为 base，即日志中的 `base_tier`。

### 3.4 第④步：多轮调整，得到目标档位

**没有会话**（第一次路由这个对话）：目标档位就是 base，reason 为 `decision`。有一种例外：对话中已经有多个用户回合，但会话记录丢了（比如 proxy 重启，又无法从 reasoning id 恢复）。这时如果 escalate ≥ 0.6，目标档位取 base+1，reason 为 `decision+escalate`。

**有会话**时，记当前档位为 cur，按以下顺序判断。前一条命中后，后面的就不再判断（第 4 条除外，它总是最后执行）：

1. **闲聊**：intent 中概率最高的是 chitchat，并且 escalate < 0.6，就保持 cur（`chitchat_stay`）。为一句"谢谢"切换模型，只会让下一轮丢失 prompt cache。
2. **新任务**：P(new_task) ≥ 0.6 时，目标档位取 base（`new_task`）：
   - base 高于 cur：直接升级，不计算成本；
   - base 低于 cur：先算 cache 经济账（见 3.7）。划算就降级（`new_task_downgrade`），不划算就保持 cur（`new_task_keep_cache`）。
3. **其余情况都按"延续"处理**。intent 中概率最高的是 new_task、但概率不到 0.6 时也算在这里，也就是说，拿不准是不是新任务时，保守地当作延续处理：
   - **从不降级**。base 比 cur 低，多半是因为跟进的消息写得很短（比如"再改一下"），而不是任务真的变简单了；
   - 只有 base 高于 cur，**并且**高于 cur 的各档概率之和 ≥ 0.5 时才升级，而且直接升到 base（`continue_upgrade`）。否则保持 cur（`continue_stay`）。
4. **escalate 兜底**（在前三条之后执行）：如果 escalate ≥ 0.6，而前面得到的目标档位不高于 cur，就把目标改为 cur+1（`escalate`，最高到 frontier）。它会覆盖 `new_task_downgrade`、`continue_stay` 等结果。用户说"还是不行"时，至少会换一个更强的模型。

汇总：

| 情况 | 什么时候升级 | 什么时候降级 |
|---|---|---|
| chitchat | 不切换（除非 escalate） | 不切换 |
| new_task（P≥0.6） | base 高于 cur 就升 | 能省 ≥25% 才降 |
| 延续 / 拿不准 | 高于 cur 的概率之和 ≥0.5 | 从不 |
| 任意情况 + escalate≥0.6 | 至少升到 cur+1 | 从不 |

### 3.5 第⑤步：在档位内选模型

各档的候选见 yaml 的 `tiers[].models`。当前配置：

| 档位 | 候选 |
|---|---|
| light | gpt-6-luna |
| standard | gpt-6.1-terra |
| strong | gpt-6.2-sol、gpt-6.1-sol |
| frontier | gpt-6.2-astra、gpt-6-astra |

候选按以下规则排序：
1. 默认按 yaml 中的顺序；
2. speed 偏好下，按观测延迟从低到高排序（延迟是成功请求的指数移动平均，α=0.2）。没有延迟数据的候选排在最后；
3. 如果会话当前的模型就在这一档，把它提到最前面，以保住 prompt cache 和加密 reasoning。

排好序后，取第一个同时满足以下两个条件的候选：
- **健康**：不在 LiteLLM 冷却中；并且最近 120 秒内的失败率不能在至少 3 次请求时达到 50%。只有 429、5xx 和超时计为失败，400 类错误不计；
- **放得下**：当前上下文 ≤ `context_window × 0.85`。

如果整档都没有可用的候选，按"先往上、再往下"的顺序找相邻档位：target, target+1, …, frontier，然后 target−1, …, light。notes 中会记录 `tier X unavailable -> Y`。如果所有档位都没有可用的候选，就使用会话当前的模型（没有会话时用 default_tier 的第一个候选），reason 加上后缀 `+no_healthy`，之后交给 LiteLLM 的 fallback 处理。

### 3.6 第⑥步：reasoning effort

effort 取最终档位的默认 effort，再按偏好偏移一级，范围限制在 low 到 high 之间：

| 档位（默认 effort） | balanced / economy | quality (+1) | speed (−1) |
|---|---|---|---|
| light (low) | low | medium | low |
| standard (medium) | medium | high | low |
| strong (medium) | medium | high | low |
| frontier (high) | high | high | medium |

不同 API 的写入位置：Responses API 写入 `reasoning.effort`，Chat Completions 写入 `reasoning_effort`，`/v1/messages` 不改写。如果设置了 `control_reasoning_effort: false`，就保留客户端传来的原值。

### 3.7 cache 经济账（降级前的判断）

Agent 会话中，每次请求都会把整段上下文重新发一遍。留在原模型时，这段前缀基本都能命中 prompt cache，价格只有全价的 1/10 到 1/20。换模型后，新模型的第一次请求要按全价读一遍。所以上下文很长时，"便宜的模型"不一定更省钱。

记 T 为当前上下文的 token 数，K 为一个回合的上游请求数（默认 6），O 为每次请求的输出 token 数（默认 600）：

```
留下的成本 = K·T·cached_cur + K·O·out_cur
切换的成本 = T·in_new + (K−1)·T·cached_new + K·O·out_new
降级条件：切换的成本 ≤ 留下的成本 × (1 − 0.25)
```

其中新模型的价格取目标档位**第一个候选**的价格。按当前价格计算的结果如下（单位为 USD/1M token，依次是 input / cached / output：luna 0.1 / 0.01 / 0.5，terra 1 / 0.05 / 5，sol 2 / 0.1 / 10，astra 8 / 0.4 / 40）：

| 切换 | 10K 上下文 | 50K | 100K | 200K | 500K | 盈亏平衡点 |
|---|---|---|---|---|---|---|
| sol → terra | ✔ 降级（切换 $0.031，留下 $0.042） | ✘ 保持 | ✘ | ✘ | ✘ | ≈11K |
| astra → sol | ✔ | ✔ | ✔ | ✘ 保持（切换 $0.536，留下 $0.624） | ✘ | ≈103K |
| sol / terra / astra → luna | ✔ | ✔ | ✔ | ✔ | ✔ | 始终划算 |

可以看出：sol 和 terra 这样只差 2 倍价格的相邻档位，上下文超过约 11K 后就不值得切换；降到 luna 时价差在 20 倍以上，始终划算。如果要调整这一取舍，可以修改 yaml 中的 `downgrade_min_saving_ratio`、`requests_per_turn_estimate`，或者在 `prices` 中覆盖价格。

升级时不做这项计算。升级是为了正确率，为此丢掉 cache 是可以接受的。

### 3.8 完整会话示例

以下示例使用 balanced 偏好，客户端为 Codex：

| # | 用户输入 | Decision 信号 | 路由结果 | reason |
|---|---|---|---|---|
| 1 | "支付服务偶发重复扣款，帮我排查" | base=strong | gpt-6.2-sol，effort medium | `decision` |
| 1a | （工具输出，Codex 再次请求） | 不调用 | gpt-6.2-sol | `sticky:tool_continuation` |
| 2 | "顺便问下 git rebase -i 怎么用" | new_task 0.9，base=light | sol → luna 始终划算，切到 gpt-6-luna | `new_task_downgrade` |
| 3 | "好的" | 不调用 | gpt-6-luna | `sticky:ack` |
| 4 | "回到扣款那个，按方案二改" | continue，base=strong，高于 light 的概率之和 0.95 | 升级到 gpt-6.2-sol | `continue_upgrade` |
| 5 | "上线后还是重复扣款" | continue，escalate 0.9 | 至少 cur+1，升到 frontier：gpt-6.2-astra，effort high | `escalate` |
| 6 | "谢谢" | 不调用 | gpt-6.2-astra | `sticky:ack` |

第 2 步从 wus 资源上的 sol 切到 xs 资源上的 luna，hook 会删除 wus 资源生成的 reasoning 条目（见 4.2）。

### 3.9 reason 速查

reason 会出现在响应头 `x-auto-router-reason` 和 JSONL 日志中。

| reason | 含义 |
|---|---|
| `pinned_by_client` | 请求头指定了档位 |
| `sticky:<skip>` | 没有调用 Decision，沿用会话档位（skip 的取值见 3.2，另外还有 `decision_error`） |
| `default:<skip>` | 没有调用 Decision，也没有会话，使用 default_tier |
| `decision` | 新会话，直接使用 base |
| `decision+escalate` | 会话记录丢失但对话有历史，且用户反馈了失败 |
| `chitchat_stay` | 闲聊，保持当前档位 |
| `new_task` | 新任务，升级或者档位不变 |
| `new_task_downgrade` | 新任务，降级划算，执行降级 |
| `new_task_keep_cache` | 新任务，降级不划算，保持当前档位 |
| `continue_upgrade` | 延续，高档概率足够，升级 |
| `continue_stay` | 延续，保持当前档位 |
| `escalate` | 用户反馈失败或要求更深入，至少升一档 |
| `…+no_healthy` | 没有健康的候选，交给 LiteLLM fallback 处理 |

## 4. 开销、可靠性与资源边界

### 4.1 路由本身的开销

- 工具循环续跑、确认语和重试都不调用 Decision，额外开销约 0.5ms。Codex 一个回合的大部分上游请求都走这条路径。
- 每次只发一个请求问全部三个问题；state 控制在约 2K token；复用连接；启动时在后台预取 Entra token。
- 连接保温：新建 TLS 连接约需 1–1.5s，热连接约 0.45s。最近 30 分钟内有请求时，每 60s 向 endpoint 发一次免费的 GET 来保持连接（实测空闲 170s 后仍为 470ms）。proxy 启动后的第一次决策仍需约 1.6s。
- 实测 Decision 时延 p50 约 440ms。Decision-1.1 按输入 token 计费，约 $0.042/1M，每次决策约 400–1800 token，成本可以忽略。
- 超时预算为 4 秒（含一次重试），连续失败 3 次后熔断 60 秒。Decision 不可用时按 3.2 的规则处理，**不会导致用户请求失败**。hook 自身出现任何异常时，也会退回默认模型。
- 选定模型后，config.yaml 中同一资源内的 fallback 仍然负责运行时兜底。

### 4.2 加密 reasoning 与资源边界

实测结论：
- 同一个 Foundry 资源上，不同 GPT 模型互相接受对方的 `encrypted_content`（双向）；
- 跨资源一律 400："Encrypted content could not be decrypted or parsed"（ai-foundry-xs ↔ ms-foundry-wus-xs，三个方向都测过）。

候选分布在两个资源上，所以 hook 每次改写请求后，都会逐条检查 `input` 里的 reasoning 条目：LiteLLM 在条目 id 中编码了来源部署，来源资源与目标模型不同的条目会被整条删除；同资源的条目、消息、工具调用和工具输出都保留。无法解析来源的条目，只在会话从另一个资源的模型切换过来时才删除。删除的代价是新模型看不到旧资源上的隐藏推理，由于切换只发生在用户回合边界，这部分推理对新回合价值有限。实测 gpt-6.2-sol(wus) → gpt-6-luna(xs) → gpt-6.2-astra(wus) 这样来回切换，每一轮都返回 200，并且带工具调用历史也正常。

运行时 fallback（config.yaml `router_settings.fallbacks`）只在同一资源内互备，因为 `encrypted_content_failover` 会拒绝把带加密历史的请求 fallback 到另一个资源的其他模型组。

### 4.3 超长上下文

Decision-1.1 的窗口是 32K，Agent 会话动辄几十万 token。state 只保留与"当前请求需要多强的模型"相关的信息：

- 当前请求：harness 块去掉后，截取头 65% + 尾 35%，上限 2600 字符；
- 最近 4 条更早的用户请求（各 ≤400 字符，越新越优先），用来消解指代；
- 上一条助手回复的摘录（≤500 字符，偏重结尾，因为提问和方案编号通常在结尾）；
- 统计信息：用户回合数、工具调用数、最近用过的工具、近似上下文大小、最近失败的工具结果数，以及一段错误摘录；
- **丢弃**：system/developer 指令、AGENTS.md、`<environment_context>`、`<turn_aborted>`、`<system-reminder>` 等 harness 注入，以及工具输出正文。对于 Codex 桌面端的 `## My request for Codex:`，只取标记之后的内容。

实测：约 197 万字符（约 52 万 token）的会话，state 约 2.4K 字符（1775 token），构造耗时 16ms，Decision 时延 441ms。上下文大小还会参与选模：候选的 `context_window × 0.85` 放不下当前上下文时会被跳过（当前候选都是 922K）。

## 5. 实测结果（2026-11-26）

- `tests/eval_decision_router.py`：29 个人工标注用例（中英文，单轮和多轮，含指代、省略、意图切换、升级诉求）。**档位准确率 29/29，意图准确率 10/10**，Decision 时延 p50 438ms。
- `tests/e2e_decision_router.py`：经由真实 proxy 全部通过。打招呼走 light；并发扣款排查走 strong(gpt-6.2-sol, wus)，2 次工具续跑全部粘滞；同会话插问简单问题被识别为新任务并降级到 gpt-6-luna(xs)，跨资源时自动删除了 1 条 wus 的 reasoning；"上线后还是重复扣款"升级到 frontier(gpt-6.2-astra)；Chat Completions 流式 + auto-fast 正常。
- 真实 Codex CLI 0.154（`codex exec`，model=auto）：首轮 terra（Decision 439ms），工具循环粘滞（0.5ms）；`resume` 跟进识别为 continue 并保持模型；"谢谢"识别为 chitchat 并保持模型。

## 6. 运维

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

## 7. 已知限制

- 档位说明和阈值是用 29 个用例校准的，还应该用真实流量的日志持续复核（可用 `log_state_preview` 抽样）。
- light、standard 档各只有一个候选，整档不可用时会改用相邻档位。
- `/v1/messages`（Anthropic 格式）只负责选模型，不改写 effort。候选池都是 GPT 部署，Claude Code 这类客户端经 litellm 转换后的兼容性未验证。
- Decision 只在回合边界做判断；一个回合内部（例如工具循环中途发现任务比预想的难）不会升级。下一条用户消息、或 escalate 信号会触发升级。
