# litellm × Azure Foundry 接入验证

在本地用 [litellm](https://github.com/BerriAI/litellm) proxy 接入 Azure Foundry 上部署的模型。上游认证使用 Microsoft Entra ID，不需要启用资源 Key。

## 目录

- `.env.example` — 配置模板，复制为 `.env` 后填写 endpoint
- `config.yaml` — litellm proxy 配置，统一使用 Entra ID 认证
- `tests/test_direct.py` — 不经过 litellm，使用 Entra ID token 直连 Azure 诊断
- `tests/test_proxy.py` — 经过本地 litellm proxy 调用全部已配置模型
- `encrypted_content_failover.py` — GPT 加密块故障切换 callback（见下文）
- `decision_router_hook.py`、`decision_router/`、`decision_router.yaml` — Microsoft-Decision-1.1 `auto` 路由（见下文）
- `codex/auto-models.json` — Codex 模型目录中 `auto` / `auto-fast` 条目的源文件
- `openssl-classic-groups.cnf` — 修复 TLS 握手被重置的 OpenSSL 配置，由 `start.sh` / `start-bg.sh` 加载
- `scripts/decision_router_report.py` — 路由日志统计
- `docs/` — 方案与实测报告

## 快速开始

```bash
cd litellm-hooks-lab
cp .env.example .env
# 编辑 .env 中的 Foundry endpoint，然后登录公司租户
az login --tenant <tenant-id>
# 当前身份需要在 Foundry/OpenAI 资源上拥有 Cognitive Services OpenAI User 角色

source .venv/bin/activate

# 安装/升级锁定的稳定版本；数据库 schema 变化后重新生成 Prisma client
uv pip install --python .venv/bin/python --upgrade -r requirements.txt
set -a; source .env; set +a
prisma generate --schema .venv/lib/python3.11/site-packages/litellm/proxy/schema.prisma

# A. 先直连 Azure 排雷
python tests/test_direct.py

# B. 起 litellm proxy（前台，方便看日志；另开终端跑测试）
set -a; source .env; set +a
LITELLM_DISABLE_NO_REDIS_WARNING=true litellm --config config.yaml --port 4000 --num_workers 1

# C. 调 proxy
python tests/test_proxy.py
```

## 模型别名说明

LiteLLM 使用 `azure/` provider 和 `DefaultAzureCredential`。在本地，它会读取 `az login` 的 Azure CLI 凭据并自动刷新 token：

| model_name | provider | URL pattern | 何时用 |
|---|---|---|---|
| `model-router` | `azure/` | Chat Completions | `AZURE_OPENAI_BASE` 上的 `model-router` 部署，由 Azure 选择底层模型 |
| `gpt-5.6-sol` | `azure/` | Chat Completions | 5.6 fallback 链首选部署 |
| `gpt-5.6-terra` | `azure/` | Chat Completions | 5.6 fallback 链第二部署 |
| `gpt-5.6-luna` | `azure/` | Chat Completions | 5.6 fallback 链最终部署 |
| `gpt-6-astra` | `azure/` | Chat Completions | Foundry 上的 `gpt-6-astra` 部署 |
| `gpt-6.2-sol` / `gpt-6.2-astra` / `gpt-6.1-terra` | `azure/` | Responses / Chat Completions | 第二个资源 `AZURE_OPENAI_BASE_WUS`（ms-foundry-wus-xs, westus）上的部署 |
| `auto` / `auto-quality` / `auto-economy` / `auto-fast` | Decision 路由 | Responses / Chat | 由 Microsoft-Decision-1.1 按回合选择模型与 effort，见下文 |

`model-router` 配置了 `use_chat_completions_api: true`：客户端也可调用 LiteLLM 的
`/v1/responses`，由代理转换为上游 Chat Completions，再返回 Responses 格式。
这不代表资源端点原生支持 Responses，也不保证支持 `previous_response_id`、加密 reasoning 或内置工具等原生功能。

## 常见坑（"litellm 无法接入 Foundry 模型"）

1. **endpoint 形状用错**：v1 面写成 `https://xxx.services.ai.azure.com/openai/v1`，传给 `azure/` provider 时要去掉 `/openai/v1`，否则 litellm 拼出来的 URL 会变成 `…/openai/v1/openai/deployments/…` 直接 404。
2. **deployment 名 vs 模型名**：`azure/<deployment>` 里的 `<deployment>` 必须和门户里部署名完全一致（含大小写、点号）。
3. **gpt-5.x 参数限制**：`temperature` 只能是 1、`max_tokens` 必须改成 `max_completion_tokens`、不支持 `top_p` 等。`litellm_settings.drop_params: true` 已经处理。
4. **litellm 版本**：当前稳定版锁定为 `1.101.0`，依赖声明见 `requirements.txt`。
5. **Responses API vs Chat Completions**：客户端发 `/v1/chat/completions`，但模型卡片只接受 `/v1/responses`，litellm 默认会走 chat。用 `use_responses_api: true` 切过去。

## GPT 加密块故障切换（实验）

[config.yaml](config.yaml) 中所有 GPT 模型默认启用该机制，认证仍使用 Entra ID。
目前没有模型组在两个资源上都有部署（`ms-foundry-wus-xs` 上的 `gpt-6-sol` 已下线，条目已删除）。要实现跨资源切换，需要在同一模型组里再配一个使用相同部署模型的备用资源。
[encrypted_content_failover.py](encrypted_content_failover.py) 通过 `litellm_settings.callbacks` 加载，替代内置的
`optional_pre_call_checks: [encrypted_content_affinity]`，不要同时启用两者，否则内置检查会先阻断跨资源切换。

1. 没有加密来源标记时，沿用 LiteLLM 默认的随机路由，并为返回的加密块编码来源。
2. 有加密块时，优先选择最近一个加密块的原节点；原节点不可用时，优先同资源节点。
3. GPT 节点发生 429、超时、连接故障或 5xx 时，hook 将其立即冷却 30 秒，模型组默认允许一次重试，显式配置的重试策略优先。
4. 同资源节点也不可用时，才选择同模型组、同部署模型的其他资源；发送前删除整个加密 reasoning 条目，不只删除 `encrypted_content` 字段。
5. 原资源恢复后，完整历史中可能混有两个资源的加密块。hook 仍优先最新来源，并清理与最终资源不兼容的旧块。
6. 消息、工具调用及工具结果保留；原始请求对象不修改。新响应的加密块编码新节点来源，后续请求继续亲和到该资源。

GPT 识别支持模型组名称、`litellm_params.model` 的部署名称，以及 `model_info.base_model` 中的 `gpt-` 前缀（忽略大小写和 provider 前缀）。
因此别名背后是 GPT、或部署名称不含 GPT 但声明了 GPT `base_model` 时，也能启用；名称完全不透明且未声明基础模型时需补齐 `base_model`。
新增 GPT 模型组无需逐个添加白名单，hook 自动为缺失的模型组重试策略补齐默认值；非 GPT 模型保持严格加密亲和，不自动增加重试。
默认策略下 400、401 和内容策略错误不重试；没有可用节点时仍返回错误，不无限重试。
清理日志包含 `model`、`origin`、`target` 和删除条目数，不记录密文、消息正文或认证信息。

### 验证

```bash
.venv/bin/python -m unittest discover -s tests -p test_encrypted_content_failover.py -v
```

[tests/test_encrypted_content_failover.py](tests/test_encrypted_content_failover.py) 以配置中的 `gpt-6-sol` 为原节点，在 `AZURE_OPENAI_BASE_WUS` 上模拟一个同模型的备用节点，并拦截所有出站异步 HTTP。
先验证内置亲和检查会在原节点冷却时阻断跨资源，再注入 429、500、503、超时和连接失败，验证跨资源请求体及成功响应。
还覆盖双向切换、同资源 Entra 亲和、完整多轮历史、流式请求首个事件前故障、备用节点的新亲和标记及不可重试错误。
当前 28 个测试通过，包括所有 6 个已配置 GPT 模型组的离线双资源场景、新 GPT 名称、别名、首次请求重试及非 GPT 隔离。
这是离线故障注入，不会调用真实 Azure，也不证明真实部署的可用性。

### 限制

- 跨资源时会丢失被删除的隐藏推理上下文；这是可用性与推理连续性的取舍，不保证回答质量不变。
- 客户端需要使用 Responses API、显式携带完整消息/工具历史（通常 `store: false`）。不支持靠 `previous_response_id` 或仅靠加密块恢复跨资源上下文；此类清理请求会拒绝发送。
- 来源判断依赖 LiteLLM 返回的 `litellm_enc:` 或 `encitem_` 标记，不猜测未标记的原生密文来自哪个资源。
- 已向客户端发送流式事件后的中途故障不由此 hook 恢复，避免重放已经输出的内容或工具操作。
- 当前实现复用锁定版本 `litellm==1.101.0` 的内部亲和辅助函数，升级时需重跑上述测试。

重启 proxy 后配置生效。

完整方案见 [docs/encrypted_content_affinity_failover_solution.md](docs/encrypted_content_affinity_failover_solution.md)。

## auto 模式（Microsoft-Decision-1.1 智能路由）

客户端把 `model` 设为 `auto`，proxy 会在每个用户回合调用 Foundry 上的 `Decision-1.1`，依据任务难度、多轮意图（延续、新任务、闲聊、升级诉求）、prompt cache 的经济账、服务负载和用户偏好，从 4 个档位中选择模型和 reasoning effort：

| 档位 | 候选（按顺序） | effort |
|---|---|---|
| light | gpt-6-luna | low |
| standard | gpt-6.1-terra | medium |
| strong | gpt-6.2-sol, gpt-6.1-sol | medium |
| frontier | gpt-6.2-astra, gpt-6-astra | high |

候选分布在两个资源上：gpt-6-luna、gpt-6.1-sol、gpt-6-astra 在 `AZURE_OPENAI_BASE`，gpt-6.2-*、gpt-6.1-terra 在 `AZURE_OPENAI_BASE_WUS`。加密 reasoning 不能跨资源解密，切换到另一资源的模型时，hook 会删除来自原资源的 reasoning 条目，同资源的条目、消息和工具调用都保留。

Agent 的工具循环续跑不调用 Decision，直接沿用当前模型；新回合约增加 0.45s。设计、实测数据和调参说明见 [docs/decision_router.md](docs/decision_router.md)，配置见 [decision_router.yaml](decision_router.yaml)。

**Codex 配置**：`~/.codex/models-azure.json` 中已加入 `auto`、`auto-fast` 两个条目（源文件为 [codex/auto-models.json](codex/auto-models.json)）。使用方式：

```bash
codex -m auto                     # 临时使用
# 或者在 ~/.codex/config.toml 中把 model = "model-router" 改为：
#   model = "auto"
#   model_reasoning_effort = "medium"   # low=省钱 / medium=均衡 / high=质量优先
```

**TLS 修复**：本机网络会重置带后量子密钥交换（OpenSSL 3.5 默认启用）的 TLS 握手。实测 Python 到 Foundry 的握手 16/20 失败，表现为 `500 Cannot connect` 并引发部署冷却。`start.sh` / `start-bg.sh` 现在通过 `OPENSSL_CONF` 加载 [openssl-classic-groups.cnf](openssl-classic-groups.cnf)，只使用经典密钥组（20/20 成功）。

```bash
.venv/bin/python -m unittest tests/test_decision_router.py      # 离线单测
.venv/bin/python tests/eval_decision_router.py                  # Decision 实时评测（29 个标注用例）
.venv/bin/python tests/e2e_decision_router.py                   # 端到端（需 proxy 运行）
.venv/bin/python scripts/decision_router_report.py              # 路由日志统计
```
