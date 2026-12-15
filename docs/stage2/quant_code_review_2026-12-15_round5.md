# PengYanBen/quant 第五轮代码审查报告

- 审查日期：2026-12-15
- 仓库：https://github.com/PengYanBen/quant
- 分支：`main`
- 审查基准：`81ab52560051d535751856fcfd570c1d95601f0d`
- 上一基准：`67c360a8ba8b58733e4ea4c5224f3fff01957c23`
- 审查方式：GitHub 最新源码、提交 diff、依赖配置、前端代码、GitHub Actions 执行日志静态审查。

## 1. 总体结论

本次最新提交已经对上一轮的部分问题进行了实质性整改：

1. CI 已删除 `prediction_selftest.py || true`，自检失败不再被忽略。
2. Compare 将模型训练责任移到回测循环中，减少重训日重复训练。
3. 模型持久化增加行情数据摘要、文件锁和按指纹隔离的产物路径。
4. API 增加 Bearer Token 认证。
5. HMM 增加跨滚动窗口状态匹配。
6. 数学特征测试有所增强。

GitHub Actions 实际结果：

| 检查项目 | 结果 |
|---|---:|
| pytest | 24 passed |
| prediction selftest | 64 PASS |
| prediction selftest | 0 FAIL |
| prediction selftest | 8 SKIP |
| Python 语法检查 | PASS |
| JavaScript 语法检查 | PASS |

CI 记录：
https://github.com/PengYanBen/quant/actions/runs/49330483910

但仍有几个值得阻止继续扩展功能的问题。

**本轮发现 3 项 P1 和 8 项 P2。建议先修复 P1，再推进后续算法与功能。**

## 2. 优先级汇总

| 编号 | 优先级 | 问题 | 状态 |
|---|---|---|---|
| R5-P1-01 | P1 | HOST 安全检查可被直接 Uvicorn 启动参数绕过 | 必须修复 |
| R5-P1-02 | P1 | 开启 Bearer 认证后，网页前端没有认证凭据传递机制 | 必须修复 |
| R5-P1-03 | P1 | 共形校准 finalizer 失败仍然静默放行 | 必须修复 |
| R5-P2-01 | P2 | 模型数据摘要缺少 pct_chg，摘要失败还会返回空字符串 | 建议修复 |
| R5-P2-02 | P2 | 模型指纹仍然没有覆盖特征计算实现版本 | 建议修复 |
| R5-P2-03 | P2 | Compare 重训失败时可能继续使用旧模型且不记录 | 建议修复 |
| R5-P2-04 | P2 | HMM mapping_confidence 数值不具有可靠的置信度含义 | 建议修复 |
| R5-P2-05 | P2 | 后端共形校准结果没有在预测前端展示 | 建议完善 |
| R5-P2-06 | P2 | CI 没有覆盖实际可选 ML 模型依赖 | 建议完善 |
| R5-P2-07 | P2 | API 认证缺少真实 HTTP 集成测试 | 建议完善 |
| R5-P2-08 | P2 | Compare 结果质量没有充分考虑模型缺失和训练失败 | 建议修复 |

---

# 3. P1 问题详情

## R5-P1-01：HOST 安全检查可以被直接 Uvicorn 启动参数绕过

**涉及文件：**
- `app/main.py`
- `run.sh`
- `README.md`

代码位置：
- https://github.com/PengYanBen/quant/blob/main/app/main.py
- https://github.com/PengYanBen/quant/blob/main/run.sh
- https://github.com/PengYanBen/quant/blob/main/README.md

### 问题原因

最新代码在 `app/main.py` 中通过环境变量检查 HOST：

```python
_host = os.getenv("HOST", "127.0.0.1").strip()

if _host and _host not in _loopback_hosts and not _api_auth_enabled:
    raise RuntimeError(...)
```

这里检查的是环境变量 `HOST`，并不是 Uvicorn 实际监听的地址。

但 README 目前仍然保留直接启动方式：

```bash
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8080
```

这种启动方式不会自动把 `--host 0.0.0.0` 写入环境变量 `HOST`。

因此，当：

```text
HOST 未设置
API_AUTH_ENABLED=0
```

直接运行上述 Uvicorn 命令时：

1. `app.main` 读取 HOST，得到默认值 `127.0.0.1`。
2. 安全检查认为是本机监听，允许启动。
3. Uvicorn 实际监听 `0.0.0.0`。
4. Bearer 认证未启用。
5. API 可能直接暴露到局域网或公网。

这意味着本次增加的启动安全检查并不能覆盖 README 中明确允许的启动方式。

### 影响

这是实际的安全边界缺陷。

开发者以为系统已经拒绝了无认证的公网监听，但通过另一种启动方式仍可能暴露全部 API。

### 解决方案

1. 删除 README 中未经安全验证的直接 Uvicorn 启动命令。
2. 统一使用一个受控启动入口。
3. 建议增加 `app/server.py`，将 Host 校验和 Uvicorn 启动整合在一起。
4. 明确规定：非 loopback 监听必须启用认证，且 Token 不得为空。
5. 对 Docker、进程管理器、反向代理等其他部署方式分别提供安全配置。
6. 如果无法确定实际监听地址，不应默认认为它是本机地址。

### 验收标准

- `HOST=0.0.0.0` 且认证关闭：拒绝启动。
- `HOST=0.0.0.0` 且认证开启但 Token 为空：拒绝启动。
- 本机监听：正常启动。
- 所有官方文档的启动入口必须经过安全检查。
- 必须增加启动入口集成测试，不能只测试字符串是否出现。

---

## R5-P1-02：开启 Bearer 认证后，网页前端无法正常调用 API

**涉及文件：**
- `app/main.py`
- `web/static/js/app.js`
- `web/static/js/prediction.js`

代码位置：
- https://github.com/PengYanBen/quant/blob/main/app/main.py
- https://github.com/PengYanBen/quant/blob/main/web/static/js/app.js
- https://github.com/PengYanBen/quant/blob/main/web/static/js/prediction.js

### 问题原因

当前认证中间件会拦截所有 `/api/` 请求：

```python
if _api_auth_enabled and request.url.path.startswith("/api/"):
    authorization = request.headers.get("Authorization", "")
    ...
```

但前端没有提供 Token 传递机制。

例如 `app.js`：

```javascript
async function api(path){
  const r = await fetch(API_BASE + path);
  if(!r.ok) throw new Error("HTTP "+r.status);
  return await r.json();
}
```

`prediction.js` 也直接使用 `fetch()` 请求预测 API，没有 Bearer Authorization Header。

### 影响

当启用：

```text
API_AUTH_ENABLED=1
API_AUTH_TOKEN=xxxx
```

服务器返回的 HTML 页面仍可能正常打开，但页面中的数据接口请求全部会收到 401。

影响范围包括：

- 首页行情数据
- 股票搜索
- K 线数据
- 选股和回测
- 模拟交易
- 次日预测
- 历史预测兑现

换句话说，外部 API 客户端可以使用 Token，但系统自己的网页没有办法完成认证。

### 解决方案

不要简单地把服务器端 Token 写进 JavaScript 或 HTML。

建议采用两种身份验证模式：

**网页访问模式：**
- 增加登录接口。
- 登录后建立服务端会话。
- 使用 HttpOnly、Secure、SameSite Cookie。
- 对有状态写操作增加 CSRF 防护。
- 页面和 API 使用同一会话身份。

**外部 API 模式：**
- 继续使用 Bearer Token。
- 提供独立 API 认证。
- 不允许普通网页静态文件直接暴露服务器密钥。

如果项目暂时不准备支持公网网页登录，则必须明确标记：开启 API_AUTH_ENABLED 后，只支持外部 API 客户端，不支持浏览器业务界面。

### 验收标准

- 本机无认证模式保持兼容。
- 开启认证后，未登录网页不能访问受保护数据。
- 登录后网页所有 API 正常运行。
- 外部 API 无 Token 返回 401。
- 正确 Token 返回正常业务结果。
- 浏览器不能通过查看页面源码获得服务端长期密钥。

---

## R5-P1-03：共形校准 finalizer 失败仍然静默放行

**涉及文件：**

`app/prediction/calibration/conformal.py`

代码位置：
https://github.com/PengYanBen/quant/blob/main/app/prediction/calibration/conformal.py

### 问题原因

上一轮已经指出该问题，但本次最新提交没有修改这个文件。

当前仍然存在：

```python
try:
    from ..models._common import finalize_targets as _finalize
    out = _finalize(out, float(current_close), _rule)
except Exception:
    pass
```

另外，交易规则构建也采用了异常后设为 `None` 的处理方式。

这意味着：

- 没有生成规则时，仍可能返回未经价格边界验证的校准区间。
- finalizer 异常时，仍会返回原本已经扩张过的区间。
- 上层 service 仍可能将结果标记为 `conformal_calibrated`。

### 影响

预测模型本身通过了交易价格限制，不代表经过共形校准后的结果也通过了。

校准会扩大 P10/P90 区间。如果扩大后没有再次通过统一价格限制，可能导致最终区间越过涨跌停边界。

这是之前建立的 fail-closed 原则存在不一致的地方。

### 解决方案

建议彻底修改：

1. 只要校准需要价格边界验证，就必须具备有效 `rule` 和 `current_close`。
2. 不允许缺少交易规则时返回未经验证的校准结果。
3. finalizer 失败后必须拒绝校准结果。
4. 可以回退到原本已经验证成功的名义预测 targets，但必须明确标记校准失败。
5. 绝对不能把未经验证的扩大区间标记为 `conformal_calibrated`。
6. 对最终价格范围执行：
   - 数值有限性检查。
   - P10/P25/P50/P75/P90 单调性检查。
   - LOW≤CLOSE≤HIGH 检查。
   - 交易价格限制检查。
   - interval 字段一致性检查。

### 验收标准

模拟 finalizer 异常时：

- `calibration_applied=false`。
- 返回明确错误原因。
- 不得输出未经验证的校准区间。
- 如果回退到名义区间，必须保留原始验证结果。
- 主板、创业板、科创板、北交所分别增加边界测试。

---

# 4. P2 问题详情

## R5-P2-01：模型数据摘要漏掉 pct_chg 字段

**涉及文件：**
- `app/prediction/models/persistence.py`
- `app/prediction/feature_engineering.py`

### 问题原因

当前 `_data_digest()` 对以下字段计算摘要：

```python
date, open, high, low, close, volume, amount
```

但 `feature_engineering.build_features()` 还使用了：

```python
pct_chg
```

而且 `pct_chg` 被直接作为 ML 特征：

```python
f["pct_chg"] = pd.to_numeric(
    d.get("pct_chg", pd.Series(np.nan, index=d.index)),
    errors="coerce"
)
```

因此可能发生：

- OHLCV 和 amount 不变。
- pct_chg 更新。
- 实际模型输入发生变化。
- 数据摘要保持不变。
- 模型指纹仍然相同。

另外，`_data_digest()` 发生异常时直接：

```python
except Exception:
    return ""
```

而 `build_fingerprint()` 仍然可以成功构建指纹。

### 影响

模型持久化可能误认为不同的特征输入是同一份数据，导致旧模型被重新加载。

### 解决方案

1. 将 `pct_chg` 纳入摘要字段。
2. 建立统一的 `MODEL_INPUT_COLUMNS`，摘要字段必须覆盖全部模型输入。
3. 如果未来新增特征字段，必须同步更新摘要字段定义。
4. 数据摘要失败时，不允许继续使用模型缓存。
5. Manifest 中增加 `data_digest_status`，不能只保存一个可能为空的摘要。

### 验收标准

- 只修改 pct_chg，指纹必须改变。
- 只修改任一实际特征输入，指纹必须改变。
- 摘要失败时强制 cache miss。
- 新增模型输入字段时有测试检查覆盖情况。

---

## R5-P2-02：模型指纹仍没有覆盖特征计算实现版本

### 问题原因

目前模型指纹已经覆盖：

- 特征列名称。
- 特征列顺序。
- 数学特征配置。
- 数学窗口。
- 模型参数。
- 数据摘要。
- 数据源和复权口径。
- 部分依赖版本。

但是没有覆盖特征计算公式本身的代码版本。

例如：

```python
rsi14 = ...
```

后续如果修改 RSI 的计算方式，但仍然保留 `rsi14` 这个特征名称，当前指纹可能仍保持不变。

### 影响

模型推理可能加载基于旧特征公式训练的模型。

这会造成训练与预测的输入语义不一致。

### 解决方案

在 `build_fingerprint()` 中增加：

```text
feature_schema_version
feature_implementation_hash
math_feature_implementation_hash
```

建议对以下文件计算 SHA-256：

- `feature_engineering.py`
- `models/math_features.py`
- 与特征生成直接相关的配置文件

也可以建立显式特征版本号，但不能只依赖特征列名。

### 验收标准

- 修改特征计算公式但不改列名，指纹必须改变。
- 修改 HMM/GARCH 数学特征公式，指纹必须改变。
- 同样代码、同样配置、同样输入得到稳定指纹。

---

## R5-P2-03：Compare 重训失败可能继续使用旧模型

**涉及文件：**

`app/prediction/backtest/compare.py`

### 问题原因

当前重训代码仍然存在：

```python
except Exception as e:
    if ml_models_cache is None:
        ml_models_cache = {}
```

如果以前已经有一批缓存模型，后来重新训练失败：

- `new_cache` 可能为空。
- `ml_models_cache` 仍保留原来的模型。
- `trained_until` 不更新。
- 旧模型继续参与后续日期的预测。
- 训练失败原因没有进入报告。

此外，`fit_models()` 内部也会捕获异常并返回 `None`。

因此，Compare 不能可靠区分：

- 模型训练成功。
- 模型训练失败。
- 缓存模型继续使用。
- 模型当前不可用。

### 影响

rolling refit 可能实际使用超过预期训练窗口的旧模型。

同时，最终 `result_quality` 可能仍显示 complete，因为当前成功率主要按预测函数是否执行成功判断，并没有充分检查所有目标模型是否可用。

### 解决方案

为每个模型增加状态：

```json
{
  "lightgbm": {
    "train_status": "success",
    "trained_until": "2026-12-10",
    "stale_days": 0,
    "last_error": null
  },
  "xgboost": {
    "train_status": "failed",
    "trained_until": "2026-12-05",
    "stale_days": 5,
    "last_error": "training_failed"
  }
}
```

具体要求：

1. 重训失败必须保存错误原因。
2. 明确是否允许继续使用旧模型。
3. 如果允许，必须标记 stale。
4. stale 模型不能被当成正常 rolling refit 模型。
5. 每个模型分别统计训练成功率。
6. 模型缺失时，`result_quality` 至少应标记为 partial/degraded，不能无条件 complete。
7. `ml_train_count` 应明确统计的是训练批次还是模型拟合数量。

### 验收标准

- 模拟 LightGBM 重训失败。
- 模拟 XGBoost 重训失败。
- 模拟其中一个模型成功、另一个模型失败。
- 检查旧模型是否被使用。
- 检查 stale 标记和结果质量。
- 检查实际训练次数。

---

## R5-P2-04：HMM mapping_confidence 不能作为可靠置信度

**涉及文件：**

`app/prediction/models/math_features.py`

### 问题原因

当前第一次建立状态映射时：

```python
confidence = 1.0
```

此时并不存在 previous_profile，实际上尚未执行跨窗口匹配。

但系统直接输出 1.0。

后续计算：

```python
confidence = 1.0 - best_cost / (1.0 + best_cost)
```

这里使用的是收益均值和波动率之间的原始距离，没有标准化。

日收益率的绝对数值通常较小，代入公式后 confidence 很容易接近 1。

### 影响

这个字段看起来像模型置信度，但并没有经过任何统计校准。

如果后续 ML 模型直接使用该特征，模型可能把一个并不可靠的高置信度指标当成强信号。

### 解决方案

1. 首次匹配时，置信度应为 null/NaN，而不是 1.0。
2. 将 `mapping_confidence` 改成语义明确的 `mapping_similarity_score`，除非后续真正完成校准。
3. 波动率和收益均值需要标准化后再比较。
4. 增加状态占比、状态样本量及匹配距离。
5. 使用状态置换的合成数据验证状态映射稳定性。
6. 如果匹配距离过大，应输出 unknown/low_confidence。

### 验收标准

- 第一次拟合不应自动输出置信度 1。
- 人工置换 HMM 原始状态编号，最终映射结果应保持一致。
- 状态特征跨滚动窗口具有稳定语义。
- 低匹配质量必须能被下游模型识别。

---

## R5-P2-05：后端共形校准结果没有在预测前端展示

**涉及文件：**
- `app/prediction/service.py`
- `web/static/js/prediction.js`

### 问题原因

当前后端已经生成：

```python
base["calibrated_targets"]
base["interval_type"]
base["calibration_applied"]
```

但是前端 `prediction.js` 仍然使用：

```javascript
const t = p.targets || {};
```

渲染 P10/P50/P90。

界面还明确写着：

```text
区间为名义 P10–P90（未经共形校准）
```

即使后端真的成功完成了共形校准，前端也没有明确展示校准结果。

### 影响

用户无法区分：

- 名义预测区间。
- 共形校准区间。
- 校准过期。
- 校准数据不足。
- 校准被拒绝。

这会使后端已经完成的校准功能无法发挥作用。

### 解决方案

建议前端同时展示：

- 名义 P10–P90。
- 校准后 P10–P90。
- interval_type。
- calibration_applied。
- calibration_rejected_reason。
- 校准样本数量和有效期。

如果产品决定只显示名义区间，也必须清楚标注校准结果仅供 API 使用，不能让用户误认为界面已经应用了校准。

### 验收标准

准备有校准和无校准两种预测样本：

- 有校准时，前端显示校准后区间。
- 无校准时，显示名义区间。
- 校准失效时，展示拒绝原因。
- 不能把未校准区间标记成已校准。

---

## R5-P2-06：CI 没有覆盖实际可选 ML 模型依赖

### 当前情况

最新 selftest：

```text
PASS=64
FAIL=0
SKIP=8
```

跳过项目包括：

- ARIMA。
- GARCH/EGARCH。
- HMM。
- LightGBM。
- XGBoost。
- 融合模型。
- Compare 的部分可选依赖路径。
- 数学特征计算。

当前 GitHub Actions 安装的主要依赖：

```bash
pip install fastapi uvicorn jinja2 pandas numpy requests akshare
```

没有安装 `requirements-prediction.txt` 中的统计模型和 ML 依赖。

### 问题原因

CI 虽然通过，但实际关键算法分支并未全部执行。

特别是 LightGBM、XGBoost、HMM 和融合路径，仍需要另外验证。

### 解决方案

将 CI 拆成两个层次：

**Core CI**
- 基础预测。
- 行情解析。
- 数据质量。
- 涨跌停约束。
- API。
- 前端语法。

**ML Integration CI**
- 安装 `requirements-prediction.txt`。
- 执行 ARIMA。
- 执行 GARCH/EGARCH。
- 执行 HMM。
- 执行 LightGBM。
- 执行 XGBoost。
- 执行融合。
- 执行 Compare 完整路径。

另外，建议逐渐锁定 CI 依赖版本，不要完全依赖每次运行时最新的 pip 解析结果。

### 验收标准

- Core CI 通过。
- ML Integration CI 通过。
- 所有跳过项有明确原因。
- 不能把没有执行的模型测试描述为已通过。
- 记录 Python、NumPy、Pandas、LightGBM、XGBoost 版本。

---

## R5-P2-07：API 认证缺少真实 HTTP 集成测试

### 问题原因

当前相关测试主要检查源码是否包含配置项：

```python
assert "API_AUTH_ENABLED" in src
assert "API_AUTH_TOKEN" in src
```

这并不能证明认证中间件的行为正确。

### 需要补充的测试

1. 认证关闭时，原有 API 正常访问。
2. 认证开启时，无 Token 返回 401。
3. 错误 Token 返回 401。
4. 正确 Bearer Token 正常访问。
5. 非 API 页面与静态资源按预期处理。
6. 非 loopback 启动时认证配置必须生效。
7. 浏览器登录与 API 调用完整流程可用。
8. 如果支持跨域前端，OPTIONS 预检不能被认证中间件提前拦截。

### 验收标准

使用 FastAPI TestClient 或实际 ASGI 测试执行，而不是仅检查源代码字符串。

---

## R5-P2-08：任务去重键仍使用简单字符串拼接

**涉及文件：**

`app/prediction/service.py`

当前：

```python
key = kind + ":" + "|".join(str(x) for x in key_payload)
```

虽然现有股票代码参数大多是固定格式，但该实现存在理论碰撞：

```text
("a|b", "c")
("a", "b|c")
```

两种参数可能产生相同字符串。

### 解决方案

使用规范化 JSON ：

```python
payload = {
    "kind": kind,
    "args": key_payload,
}
```

再执行：

```python
json.dumps(
    payload,
    sort_keys=True,
    separators=(",", ":")
)
```

最后使用 SHA-256 作为去重键。

要求区分 None、字符串、整数、列表等类型。

### 验收标准

- 不同参数必须获得不同 key。
- 相同语义参数产生稳定 key。
- 并发相同参数仍只创建一个任务。
- 队列容量和 semaphore 不泄漏。

---

# 5. 上一轮问题整改复核

| 原问题 | 本轮结果 |
|---|---|
| CI selftest 使用 `|| true` | 已修复，实际 PASS64/FAIL0 |
| API 认证 | 已增加，但启动绕过和前端兼容仍有问题 |
| rolling refit 重训顺序 | 已实质改善 |
| 模型数据内容指纹 | 已增加，但漏掉 pct_chg 且 hash 异常会退化为空 |
| HMM 状态跨窗口匹配 | 已增加，但 confidence 定义不可靠 |
| 共形校准 fail-closed | 仍未修复 |
| 数学特征测试 | 有所增强，但尚未验证实际有效特征数值 |
| Compare 失败透明度 | 仍不完整 |

# 6. 推荐整改顺序

## 第一批：安全和结果正确性

1. R5-P1-01：修复实际监听地址安全校验绕过。
2. R5-P1-02：增加可供网页使用的认证会话。
3. R5-P1-03：共形校准 finalizer 异常必须 fail-closed。

## 第二批：模型可靠性

4. R5-P2-01：补齐数据摘要字段并禁止摘要失败时使用缓存。
5. R5-P2-02：特征实现代码纳入模型指纹。
6. R5-P2-03：Compare 训练失败必须透明化，避免静默使用过期模型。
7. R5-P2-04：修正 HMM mapping_confidence 的含义和计算。

## 第三批：产品与持续集成

8. R5-P2-05：前端展示实际校准结果。
9. R5-P2-06：增加 ML Integration CI。
10. R5-P2-07：API 认证集成测试。
11. R5-P2-08：规范化任务去重键。

# 7. 给 Codex / Agent 的完整整改要求

```text
项目：PengYanBen/quant
当前基准：main
当前最新提交：81ab52560051d535751856fcfd570c1d95601f0d

请执行第五轮代码审查整改。

不要盲目照抄报告，要先读取当前仓库、验证问题是否仍然存在，再实施修复。

第一阶段：
- 修复 Uvicorn --host 与 HOST 环境变量不一致造成的认证绕过。
- 统一项目正式启动入口。
- 修复 API Bearer 认证与网页前端不兼容。
- 修复 conformal.widen_targets 的 fail-open 问题。

第二阶段：
- 将 pct_chg 和所有模型输入字段纳入 data_digest。
- digest 失败时必须 fail-closed。
- 将特征工程代码版本纳入模型 fingerprint。
- Compare 训练失败不得静默使用旧模型。
- 增加模型级训练状态、stale_days、last_error 和 result_quality。
- 修复 HMM mapping_confidence 的定义。

第三阶段：
- 让预测页面展示 calibrated_targets 和 interval_type。
- 增加 ML Integration CI。
- 增加 API 认证的真实 HTTP 测试。
- 任务去重 key 使用规范化 JSON + SHA-256。

开发要求：
1. 不允许只修改测试让测试通过。
2. 不允许用 except: pass 隐藏关键错误。
3. 不允许用未经验证的预测区间覆盖已经通过验证的原始结果。
4. 不允许回测训练使用预测日之后的数据。
5. 不允许静默复用过期模型。
6. 保持原有本机启动模式兼容。
7. 所有新增安全行为必须有真实 HTTP 或启动集成测试。
8. 每项整改都需要有对应回归测试。

完成后：
- 运行全部 pytest。
- 运行 prediction_selftest。
- 运行 Python 语法检查。
- 运行 JS 语法检查。
- 运行 Core CI。
- 运行 ML Integration CI。
- 检查所有 SKIP 项及原因。
- 检查 git diff。
- 确认没有覆盖用户未提交修改。
- 按阶段分别提交 GitHub。
- 新增 docs/stage2/code-review-remediation-report-round5.md。
- 提交信息中明确列出实际修复的 P1/P2、测试数量和 PASS/FAIL/SKIP。

最终给出逐项整改报告，不能把没有执行的测试写成 PASS。
```

# 8. 最终结论

本轮整改的进步比较明显：CI 已经能够真正阻断预测自检失败，Compare 训练顺序也更加合理，模型缓存开始具备数据内容指纹。

但系统目前还不能认为已经具备完整的公网部署安全性，也不能认为共形校准和 ML 回测的所有异常路径都已可靠处理。

**当前最优先的三项工作是：启动安全、网页认证兼容、共形校准 fail-closed。**

完成这三项后，再处理模型指纹和 Compare 训练失败透明化。暂时不建议继续增加新预测算法，先把已有算法的训练、预测、缓存、校准和回测链路做扎实。

审查基准：
https://github.com/PengYanBen/quant/commit/81ab52560051d535751856fcfd570c1d95601f0d

CI：
https://github.com/PengYanBen/quant/actions/runs/49330483910
