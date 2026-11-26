# gpt-5.6 (sol / terra / luna) encrypted_content 跨部署引用 —— 测试报告

## 1. 背景

客户在使用 Responses API（reasoning 模型）时遇到级联 503：

```
litellm.ServiceUnavailableError: The deployment that produced this encrypted_content is
currently unavailable (likely cooled down), and no deployment on the same encryption
boundary is configured. Retry later or configure a deployment with the same (api_base, api_key).
Received Model Group=gpt-5.6-sol
Available Model Group Fallbacks=['gpt-5.6-terra']
Error doing the fallback: ... Received Model Group=gpt-5.6-terra
Available Model Group Fallbacks=['gpt-5.6-luna']
Error doing the fallback: ...
```

本报告用**真实资源**验证 `gpt-5.6-sol` 产出的 reasoning item（携带 `encrypted_content`）
能否被 `gpt-5.6-terra` 引用，并分别从**直连 Azure**与**走 litellm proxy**两条路径给出结论。

---

## 2. 根因（一句话）

Responses API 在 `store:false` + `include:["reasoning.encrypted_content"]` 时返回的
加密推理内容，被 Azure **绑定在“产出它的那台资源”**上，即“加密边界” = `(api_base, api_key)`。

litellm 的 `encrypted_content_affinity` 预检会把携带该内容的续轮**钉回**原始部署：
- 若续轮的候选/兜底部署与原始部署**同一加密边界** → 放行，成功；
- 若原始部署冷却且**没有同边界对等部署** → fail-fast 抛 503（客户的错误）。

客户的 `sol/terra/luna` 位于**不同加密边界**（不同资源/不同 key），所以跨边界 fallback 全部 503。

---

## 3. 测试环境

| 项目 | 值 |
|---|---|
| Foundry endpoint (v1) | `https://ai-foundry-xs.services.ai.azure.com/openai/v1` |
| 部署 | `gpt-5.6-sol`、`gpt-5.6-terra`、`gpt-5.6-luna`（**同一资源、同一 key**） |
| litellm 版本 | 1.87.0 |
| Proxy | `http://127.0.0.1:4000`（`config.yaml`，`optional_pre_call_checks: ["encrypted_content_affinity"]` 已开启） |
| reasoning 触发参数 | `max_output_tokens=32` + `reasoning.effort=low`（可稳定产出带 encrypted_content 的 reasoning item） |

### litellm proxy 关键配置（`config.yaml`）

```yaml
model_list:
  - model_name: gpt-5.6-sol
    litellm_params:
      model: openai/gpt-5.6-sol
      api_base: os.environ/AZURE_OPENAI_BASE_V1
      api_key: os.environ/AZURE_OPENAI_API_KEY
  - model_name: gpt-5.6-terra
    litellm_params:
      model: openai/gpt-5.6-terra
      api_base: os.environ/AZURE_OPENAI_BASE_V1   # 与 sol 同一 (api_base, api_key)
      api_key: os.environ/AZURE_OPENAI_API_KEY
  - model_name: gpt-5.6-luna
    litellm_params:
      model: openai/gpt-5.6-luna
      api_base: os.environ/AZURE_OPENAI_BASE_V1
      api_key: os.environ/AZURE_OPENAI_API_KEY

router_settings:
  fallbacks:
    - gpt-5.6-sol: ["gpt-5.6-terra"]
    - gpt-5.6-terra: ["gpt-5.6-luna"]
  optional_pre_call_checks: ["encrypted_content_affinity"]
```

---

## 4. 测试一：直连 Azure（不经过 litellm）

**脚本**：`tests/test_cross_deployment_reasoning.py`

**步骤**：
1. `gpt-5.6-sol` 产出带 `encrypted_content` 的 reasoning item；
2. 把该 item 放进 `gpt-5.6-terra` 的 `input` 续一轮；
3. 反向对照：篡改 `encrypted_content` 一个字符后再发给 terra。

**结果**：

| 步骤 | 输入 | 结果 |
|---|---|---|
| Step 1 | sol 产出 reasoning（`enc_len≈932`） | ✅ 拿到 |
| Step 2 | sol-reasoning → terra | **HTTP 200 接受** ✅ |
| Step 3 | 篡改后的 reasoning → terra | **HTTP 400 `invalid_encrypted_content`** ✅ |

Step 3 错误信息：
```
The encrypted content for item rs_0167... could not be verified.
Reason: Encrypted content could not be decrypted.
```

**结论**：terra **真的在解密校验**（原始通过、篡改失败），Step 2 的 200 是货真价实的跨部署引用成功。
=> **加密边界是 per-资源，不是 per-部署**。

---

## 5. 测试二：走 litellm proxy（实际配置环境）

**脚本**：`tests/test_proxy_cross_deployment_reasoning.py`
直接打 `http://127.0.0.1:4000/v1/responses`，用 `LITELLM_MASTER_KEY`，不自建 Router。

**步骤**：
1. 请求 `gpt-5.6-sol` 拿 reasoning item；
2. 请求 `gpt-5.6-terra`，`input` 带上该 reasoning item；
3. 用响应头 `x-litellm-model-id` 看真正服务的部署。

**结果**：

| 步骤 | 请求 model | HTTP | 服务部署 (`x-litellm-model-id`) |
|---|---|---|---|
| Step 1 | gpt-5.6-sol | 200 | `1b9fd9d5…`（sol 部署） |
| Step 2 | gpt-5.6-terra（带 sol reasoning） | **200 ✅** | `fae64ed8…`（**terra 部署，不同 id**） |

- `litellm_enc` 前缀 = True，说明 litellm 已把原始部署 model_id 编码进 encrypted_content；
- Step 2 的 `served` 与 Step 1 不同 => 续轮**确实落在 terra**，且 terra 成功引用 sol 的加密 reasoning。

**结论**：在你的实际 proxy 环境下，跨部署引用可用。`encrypted_content_affinity` 预检
确认 terra 与 sol **同一加密边界**后，把 terra 当作合法“同边界对等部署”放行到 terra。

---

## 6. 附：客户 503 的复现（跨加密边界）

**脚本**：`tests/test_real_repro_litellm.py`（真实 Azure 调用 + 真实 encrypted_content）

| 场景 | 拓扑 | sol 冷却后续轮 | 结果 |
|---|---|---|---|
| A | 三者**同一** `(api_base, api_key)` | fallback → terra | **HTTP 200 成功兜底** |
| B | 三者**不同**加密边界（复刻客户） | fallback → terra → luna | **逐字复现客户 503 级联** |

=> 只有**跨加密边界**时才会触发客户那个 503；同边界时 fallback 能正常兜底。

---

## 7. 结论与建议

1. **现象本质**：`encrypted_content` 绑定加密边界 `(api_base, api_key)`；跨边界无法解密。
   实测证明该边界是 **per-资源**（同资源不同部署可互相引用）。

2. **`encrypted_content_affinity` 的作用**：它是一把双刃守卫——
   - 同边界多部署：确认对等部署后放行，保证 reasoning 续轮连续性（**正面**）；
   - 跨边界多部署：fail-fast 抛清晰 503，替 Azure 提前拦截注定失败的 `invalid_encrypted_content`（**负面表现，但比 400 更可读**）。
   - 关掉它**不能修复**跨边界问题，只会把 503 变成更难懂的 Azure 400。

3. **修复建议**（按拓扑取舍）：
   - **推荐**：让互为 fallback 的部署共享同一 `(api_base, api_key)`（同资源）——本环境的 sol/terra/luna 即如此，天然可兜底。
   - 若必须跨资源：改用 `store:true` + `previous_response_id`（服务端存推理状态），
     或客户端在跨组重试前**剥掉旧的 reasoning/encrypted_content items**。
   - 降低触发频率：提高 cooldown 容忍度、对原始部署做带 `Retry-After` 的退避重试。

---

## 附录：脚本清单

| 脚本 | 用途 |
|---|---|
| `tests/test_cross_deployment_reasoning.py` | 直连 Azure：验证 sol reasoning 被 terra 引用（含篡改对照） |
| `tests/test_proxy_cross_deployment_reasoning.py` | 走实际 litellm proxy：验证跨部署引用 |
| `tests/test_litellm_cross_deployment_reasoning.py` | 自建 Router：affinity ON/OFF 对比 |
| `tests/test_real_repro_litellm.py` | 真实 Azure：同边界成功 vs 跨边界复现客户 503 |
| `tests/test_real_encrypted_content.py` | 直连 Azure：sol 内容送 terra/luna 是否被接受 |
