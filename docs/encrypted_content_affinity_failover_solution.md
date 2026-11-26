# GPT 加密推理块亲和与跨资源故障切换方案

日期：2026-10-08  
实现环境：LiteLLM 1.101.0、Azure Foundry、Responses API、Entra ID 认证  
当前启用范围：自动识别所有 GPT 模型组及其别名；非 GPT 模型组保持严格亲和

## 1. 问题背景

Responses API 的无状态多轮请求通常使用以下参数，客户端把返回的 reasoning 条目放回下一轮 `input`：

```json
{
  "model": "gpt-6-sol",
  "store": false,
  "include": ["reasoning.encrypted_content"]
}
```

其中的 `encrypted_content` 是加密推理内容，不能假设它在不同 Azure 资源之间兼容。
本项目此前的真实资源实验表明，同资源的不同部署可以引用彼此的加密块；**跨部署不等于跨资源**。

LiteLLM 的 `encrypted_content_affinity` 会为响应中的加密块编码来源节点，后续请求优先路由到该节点或同加密边界的节点。
这可以避免把不兼容的密文送到其他资源，触发上游 `invalid_encrypted_content` 400。

但当原节点出现 429、冷却或其他故障，且没有可用的同资源节点时，内置亲和检查会在 HTTP 请求发出前阻断跨资源切换。
根据原节点状态，可能返回 429 或 503，例如：

```text
The deployment that produced this encrypted_content is currently unavailable
(likely cooled down), and no deployment on the same encryption boundary is configured.
```

因此会出现：另一资源的同类模型仍然可用，但客户端请求因加密亲和而失败。

## 2. 方案与取舍

采用“**亲和优先，故障时清理加密块再跨资源重试**”：

1. 优先选择最近一个加密块的来源节点。
2. 来源节点不可用时，优先选择同加密边界的可用节点，不丢弃兼容的加密块。
3. 原资源没有可用节点时，允许选择同模型组、同部署模型的其他资源。
4. 在最终节点确定后、发送请求前，删除不兼容的加密 reasoning 条目，保留消息和工具历史。
5. 新响应编码新节点来源，后续请求继续亲和到新资源。

这个方案不是跨资源解密或迁移加密块，而是以丢弃部分隐藏推理上下文换取可用性。
显式消息和工具结果可以保留，但不能保证推理连续性或回答质量完全不变。

```mermaid
flowchart TD
    A[收到 Responses 请求] --> B{有 LiteLLM 加密来源标记?}
    B -- 否 --> C[沿用默认随机路由]
    B -- 是 --> D[读取最近一个加密块的来源]
    D --> E{来源节点可用?}
    E -- 是 --> F[亲和到来源节点]
    E -- 否 --> G{同资源节点可用?}
    G -- 是 --> H[选择同资源节点]
    G -- 否 --> I{允许跨资源且有同模型候选?}
    I -- 否 --> J[返回错误]
    I -- 是 --> K[选择其他资源节点]
    C --> L[发送请求]
    F --> M[清理历史中不兼容的旧加密块]
    H --> M
    K --> N[删除整个加密 reasoning 条目]
    M --> L
    N --> L
    L --> O{发生可重试故障?}
    O -- 是 --> P[当前节点冷却 30 秒]
    P --> Q{还有重试预算?}
    Q -- 是 --> B
    Q -- 否 --> J
    O -- 否 --> R[返回结果或不可重试错误]
```

该流程中的故障切换对所有识别出的 GPT 模型组启用。没有加密来源标记的普通请求仍采用默认 `simple-shuffle`，在可用节点中随机选择，不是固定主备。
跨资源候选仍需满足同模型组、同部署模型的约束，不会把不同 GPT 版本或不同模型组自动当成可互换资源。

## 3. Hook 实现

实现文件：[../encrypted_content_failover.py](../encrypted_content_failover.py)。
`EncryptedContentFailoverHook` 继承 LiteLLM 的 `EncryptedContentAffinityCheck`，复用来源标记解析和不可用节点错误处理。
默认 `model_groups=None` 自动识别 GPT：模型组名称、`litellm_params.model` 或 `model_info.base_model` 中任一名称带 `gpt-` 前缀即可，忽略大小写和 provider 前缀。
例如别名 `assistant-primary` 指向 `azure/gpt-6-sol`，或指向 `azure/sol` 但声明 `base_model: gpt-5.4`，都能启用。
若所有名称都不包含模型系列信息，需要配置 `model_info.base_model`，hook 不猜测基础模型。
非 GPT 模型组继续使用严格亲和，既不放行跨资源密文，也不自动添加 GPT 重试策略。
仍可通过构造参数 `model_groups` 设置显式白名单；空元组可禁用跨资源故障切换。

### 3.1 候选节点筛选

扩展点：`async_filter_deployments`。

- 识别 `litellm_enc:` 密文包装和 `encitem_` 条目 ID 中的来源节点。
- 对 GPT 模型组从 `input` 尾部查找最近的来源标记，避免旧块把完整历史引回旧资源。
- 来源节点健康时固定到来源节点，否则优先同资源节点。
- 同资源节点也不可用时，放行满足相同 `model_name` 和 `litellm_params.model` 的其他健康节点。
- 没有合适候选，或来源节点已不在配置中时，返回错误，不随意猜测来源。

必须在这一层放行候选。**只有发送前清理 hook 不够**，因为内置亲和筛选可能先抛错，HTTP hook 根本不会执行。

### 3.2 发送前清理

扩展点：`async_pre_call_deployment_hook`。

最终节点确定后，根据其加密边界处理请求：

| 情况 | 处理 |
|---|---|
| 仍在最近来源的同一资源 | 保留兼容加密块，清理其他资源遗留的旧块 |
| 切换到另一资源 | 删除整个加密 reasoning 条目，不只删除 `encrypted_content` 字段 |
| 清理后没有剩余历史 | 拒绝发送，返回 `BadRequestError` |
| 清理请求依赖 `previous_response_id` | 拒绝发送，避免引用其他资源上的服务端状态 |

清理识别 `type: reasoning`、包含 `encrypted_content` 的条目，以及 ID 带 `encitem_` 前缀的条目。
消息、`function_call`、`function_call_output` 等显式历史保留。
清理使用新的请求字典和深拷贝后的 `input`，不会删除客户端原始请求对象中的条目。

本项目按 `(api_base 去掉尾部斜杠, api_key)` 比较加密边界。
现有节点使用同一进程的 `DefaultAzureCredential`，未配置 API key，因此比较时 `api_key` 为 `None`，不同资源由 `api_base` 区分。
这是当前配置下的判断方式，不代表已经验证任意认证身份组合的加密互通性。

### 3.3 故障冷却

扩展点：`async_post_call_failure_deployment_hook`。

对启用的 GPT 模型组中状态码为 408、429 或 5xx 的失败节点，立即加入 30 秒冷却。
这样同一次请求重试时，候选池不会继续把请求固定到刚刚失败的节点。
hook 在首次路由筛选时，为没有显式策略的 GPT 模型组自动补齐 `GPT_RETRY_POLICY`，默认允许一次重试。
这也覆盖不携带加密块的首次请求。已有 `model_group_retry_policy` 条目不会被覆盖，显式设置零次重试仍然有效。
每个 GPT 模型组使用独立的默认策略副本，非 GPT 不增加策略，不无限循环。

清理日志示例：

```text
Encrypted-content failover: model=gpt-6-sol origin=sol-0 target=sol-1 removed_items=1
```

`sol-0`、`sol-1` 是离线测试使用的节点 ID。日志包含模型、来源节点、目标节点和删除条目数，不记录密文、消息正文或认证信息。

## 4. 当前配置

完整配置见 [../config.yaml](../config.yaml)。原节点保留，新资源作为第二个同名节点加入：

```yaml
model_list:
  - model_name: gpt-6-sol
    litellm_params:
      model: azure/gpt-6-sol
      api_base: os.environ/AZURE_OPENAI_BASE
      api_version: os.environ/AZURE_OPENAI_API_VERSION

  - model_name: gpt-6-sol
    litellm_params:
      model: azure/gpt-6-sol
      api_base: https://ms-foundry-wus-xs.services.ai.azure.com
      api_version: os.environ/AZURE_OPENAI_API_VERSION
      use_responses_api: true

litellm_settings:
  callbacks: [encrypted_content_failover.encrypted_content_failover_hook]
  enable_azure_ad_token_refresh: true
  drop_params: true

router_settings:
  model_group_retry_policy:
    gpt-6-sol:
      DefaultRetries: 1
      BadRequestErrorRetries: 0
      AuthenticationErrorRetries: 0
      ContentPolicyViolationErrorRetries: 0
      RateLimitErrorRetries: 1
      InternalServerErrorRetries: 1
      ServiceUnavailableErrorRetries: 1
      TimeoutErrorRetries: 1
```

上面是方案相关配置摘录，其他节点和已有 fallback 链没有删除。
两个节点沿用 Entra ID 认证，不新增 API key。
摘录中的 `gpt-6-sol` 重试条目是已有显式配置；其他 GPT 模型组由 hook 自动补齐同样的默认策略，无需复制此条目。
目前其他 GPT 模型组只有一个配置节点；启用机制不会凭空创建备用资源，真正跨资源切换仍需配置同组、同部署模型的另一个节点。

注意：

- 自定义 callback 替代内置 `optional_pre_call_checks: [encrypted_content_affinity]`，不能同时启用，否则内置检查仍可能先阻断跨资源切换。
- 当前版本中 Azure HTTP 500 可能映射为 `litellm.APIError`，不是 `InternalServerError`，因此需要 `DefaultRetries: 1` 覆盖这类错误。
- 默认策略设置 BadRequest、Authentication 和内容策略错误重试次数为 0；已验证 400、401 不触发故障切换。自定义显式策略由使用者控制。
- callback 在代理请求时绑定当前 Router，避免重载后继续引用旧 Router。
- 重启 proxy 后配置生效；本文不宣称已重启或完成真实 Azure 联调。

## 5. 故障场景验证

测试文件：[../tests/test_encrypted_content_failover.py](../tests/test_encrypted_content_failover.py)。
测试使用当前配置中的两个资源地址，经真实 LiteLLM Router 和请求转换链执行，并拦截所有出站异步 HTTP，注入响应或传输异常。
不需要真实 Azure token，不调用真实 Azure 服务。
GPT 范围测试为每个已配置模型组构造离线的同组双资源节点，不代表已为这些模型增加真实 Azure 部署。

从项目根目录执行：

```bash
.venv/bin/python -m unittest discover -s tests -p test_encrypted_content_failover.py -v
```

本次验证结果：**28 个测试全部通过，编辑器诊断无错误**。

| 验证范围 | 注入条件或操作 | 已验证结果 |
|---|---|---|
| 原问题对照 | 内置亲和检查，原节点冷却 | HTTP 发出前返回 503，阻断跨资源候选 |
| 健康节点亲和 | 原节点健康 | 只调用原资源，保留密文 |
| 限流与服务故障 | 原节点返回 429、500、503 | 冷却原节点，清理加密条目，另一资源返回模拟成功响应 |
| 传输故障 | `ReadTimeout`、`ConnectError` | 跨资源重试成功 |
| 双向切换 | 新增资源故障 | 可以切回原资源 |
| 预先冷却 | 请求开始前冷却原节点 | 不向原资源发送 HTTP，直接选择另一资源 |
| 同资源优先 | 同资源 peer 与跨资源节点同时可用 | 优先同资源 peer，无 API key 的 Entra 配置保留兼容密文 |
| 新响应亲和 | 切换后的响应返回新加密块 | 来源标记更新，下一轮继续路由到新节点 |
| 完整多轮历史 | 混合两个资源的加密块，旧节点已恢复 | 亲和到最近来源，仅清理不兼容的旧块 |
| 来源 ID | 仅条目 ID 带来源标记，密文未包装 | 仍能识别来源并故障切换 |
| 流式请求 | 首个事件前返回 429 | 切换成功，流式 reasoning 来源标记正确 |
| 不可重试错误 | 400、401 | 不切换到另一资源 |
| 无可用节点 | 两个节点都冷却 | 返回 503，不发送 HTTP |
| 上下文安全 | 仅加密块，或清理请求携带 `previous_response_id` | 返回 400，不发送不完整的跨资源请求 |
| GPT 启用范围 | 当前 6 个 GPT 模型组、新 GPT 名称 | 自动补齐重试策略，跨资源重试成功 |
| GPT 别名 | 底层部署名为 GPT，或通过 `base_model` 声明 GPT | 正确识别并故障切换 |
| 首次请求 | 不携带加密块的 GPT 请求返回 429 | 自动重试，保留完整输入 |
| 模型隔离 | 非 GPT 模型组，或不同 GPT 模型组的候选 | 不被错误放行，不给非 GPT 添加默认重试 |
| 策略兼容 | 显式零次重试，或显式空白名单 | 不覆盖显式策略，可禁用跨资源故障切换 |
| 配置加载 | 通过代理配置加载 callback | callback 加载、Router 绑定及刷新符合预期 |

典型成功路径：

```text
客户端携带原资源 reasoning 和消息/工具历史
  -> 原资源返回 429
  -> 原节点冷却 30 秒
  -> Router 执行一次重试，选择另一资源
  -> hook 删除加密 reasoning，保留显式历史
  -> 另一资源返回模拟 HTTP 200
  -> 新加密块标记为新节点，下一轮继续亲和到新资源
```

这些结果验证的是**路由、故障切换和请求清理逻辑**，不是实际模型质量、真实密文解密结果或 Azure 部署可用性。

## 6. 适用条件与限制

- 客户端使用 Responses API，并显式携带消息和工具历史，通常采用 `store: false`。
- 删除加密块会丢失隐藏推理上下文；不能把故障切换等同于无损会话迁移。
- 不支持只靠 `previous_response_id` 或仅靠加密块重建跨资源上下文。
- 来源识别依赖 LiteLLM 的 `litellm_enc:` 或 `encitem_` 标记，不猜测未标记的原生密文来自哪个资源。
- 所有被识别的 GPT 模型组启用跨资源重试，非 GPT 保持严格亲和；备用节点必须属于同模型组并使用相同部署模型。
- 名称不透明的 GPT 部署需声明 `model_info.base_model`；不能仅凭资源地址识别底层模型系列。
- 流式验证覆盖首个事件前失败。已经向客户端输出事件后的中途故障不由此 hook 恢复，避免重放内容或工具操作。
- 消息和工具历史需要由客户端正确维护；hook 不补齐缺失的业务上下文，也不提供工具操作幂等保证。
- 本实现复用 LiteLLM 1.101.0 的内部辅助函数，升级版本时必须重跑定向测试。
- 固定 30 秒冷却属于实验设置；生产应用仍需评估限流退避、Retry-After、并发冷却及日志监控。
- 本次未进行真实 Azure 跨资源联调，也未评估丢弃隐藏推理内容后的回答质量。

## 7. 结论

离线故障注入已经证明：保留亲和优先的前提下，可以在原资源故障时放行同模型的跨资源候选，并在发送前清理不兼容加密块，避免亲和检查把可用的另一资源完全挡住。

方案的关键是同时处理候选筛选、故障冷却和发送前清理，并正确处理切换后完整历史中的新旧加密块。
代价是部分隐藏推理上下文丢失。该实现已扩展到所有识别出的 GPT 模型组及别名，并在当前两个 `gpt-6-sol` 资源基础上完成离线验证；真实服务可用性与回答质量仍需后续联调确认。