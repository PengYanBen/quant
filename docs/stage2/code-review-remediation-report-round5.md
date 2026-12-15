# 第五轮代码审查整改报告（R5 Remediation）

- 整改日期：2026-12-15
- 仓库：https://github.com/PengYanBen/quant
- 分支：`main`
- 审查基准（整改前 HEAD）：`81ab52560051d535751856fcfd570c1d95601f0d`
- 审查文档：`docs/stage2/quant_code_review_2026-12-15_round5.md`
- 整改方式：先读取当前仓库逐条复验问题是否仍存在，再实施修复并补回归测试（未盲目照抄报告）。

---

## 1. 总体结论

本轮针对审查报告列出的 **3 项 P1 + 8 项 P2** 全部完成修复，并新增/加强了对应回归测试。核心原则：

- 不以「改测试让测试变绿」为目的，而是改**行为契约**并补**真实 HTTP / 启动 / 行为测试**；
- 不静默 fail-open：共形校准缺规则/现价/finalize 异常一律拒绝；
- 不静默复用过期模型；摘要失败强制 cache miss；
- 认证同时支持外部 API（Bearer）与浏览器（会话 Cookie），长期 token 不进前端源码。

### 整改清单

| 编号 | 优先级 | 问题 | 状态 | 关键验证 |
|---|---|---|---|---|
| R5-P1-01 | P1 | HOST 安全检查可被 `uvicorn --host` 直启绕过 | ✅ 已修复 | `tests/.../TestStartupValidation`（真实 subprocess 跑 `app.server`） |
| R5-P1-02 | P1 | 开启 Bearer 认证后网页前端无法调用 API | ✅ 已修复 | `TestApiAuthIntegration`（真实 TestClient，401/正确 token/会话/CSRF/OPTIONS） |
| R5-P1-03 | P1 | 共形校准 finalizer 失败仍静默放行 | ✅ 已修复 | `TestConformalFailClosed` + 自检 `P2-09/R5-P1-03` 用例 |
| R5-P2-01 | P2 | 数据摘要漏掉 pct_chg，失败返回空串 | ✅ 已修复 | `TestPersistenceDigestAndFingerprint` |
| R5-P2-02 | P2 | 模型指纹未覆盖特征实现版本 | ✅ 已修复 | 同上（feature_implementation_hash 稳定/非 na） |
| R5-P2-03 | P2 | Compare 重训失败可能静默复用旧模型、result_quality 无条件 complete | ✅ 已修复 | `TestCompareModelStatus` |
| R5-P2-04 | P2 | HMM mapping_confidence 数值不可靠 | ✅ 已修复 | `TestHMMSimilarity` |
| R5-P2-05 | P2 | 后端共形校准结果未在前端展示 | ✅ 已修复 | `web/static/js/prediction.js`（名义 vs 校准后 + 区间类型 + 拒绝原因） |
| R5-P2-06 | P2 | CI 未覆盖可选 ML 依赖 | ✅ 已修复 | `.github/workflows/ci.yml` 拆 Core CI + ML Integration CI |
| R5-P2-07 | P2 | API 认证缺少真实 HTTP 集成测试 | ✅ 已修复 | `TestApiAuthIntegration` |
| R5-P2-08 | P2 | 任务去重键简单字符串拼接可碰撞 | ✅ 已修复 | `TestDedupKey` |

> 说明：审查报告「优先级汇总表」中 R5-P2-08 一栏文字误写为「Compare 结果质量」，而其详情章节与第 6 节整改顺序均指向「任务去重键」。本报告按详情章节处理：**P2-03 覆盖 Compare 训练失败透明化 + result_quality（含"模型缺失/训练失败"）**，**P2-08 覆盖去重键规范化**。

---

## 2. P1 问题整改详情

### R5-P1-01：HOST 安全检查可被 direkt Uvicorn 启动参数绕过

**根因**：旧实现只在 `app/main.py` 读取环境变量 `HOST` 做校验，而 README 提供的 `python3 -m uvicorn app.main:app --host 0.0.0.0` 不会把 `--host` 写入 `HOST` 环境变量，于是校验形同虚设。

**修复**：
- 新增 **`app/server.py`** 受控启动入口：`python -m app.server --host H --port P [--check-only]`。启动前调用 `app/auth.py::validate_startup_config(host)` 校验**实际监听地址**：非 loopback（非 127.0.0.1/localhost/::1）必须 `API_AUTH_ENABLED=1` 且 `API_AUTH_TOKEN` 非空，否则 `stderr` 打印拒绝原因并以非零码退出。
- **`run.sh`** 改为 `exec python3 -m app.server --host "$HOST" --port "$PORT"`，统一走受控入口（保留端口占用自动换端口）。
- **`app/main.py`** 保留一道防御性校验（导入时按 `HOST` 环境变量校验），但仍以 `app/server.py` 为唯一官方入口。
- **`README.md`** 删除未经校验的 `uvicorn --host 0.0.0.0` 直启命令，改为 `python3 -m app.server ...`。

**验收/测试**（真实 subprocess 跑入口，不是字符串匹配）：
- `HOST=0.0.0.0` 且认证关闭 → 拒绝启动（非零码，含"拒绝"）；
- `HOST=0.0.0.0` 且认证开启但 token 空 → 拒绝启动；
- 本机 `127.0.0.1` → 校验通过（`--check-only` 返回 0）；
- `HOST=0.0.0.0` 且认证开启 + 非空 token → 校验通过。

**诚实限制**：若有人**故意**绕过 `app/server.py`、直接用 `uvicorn --host 0.0.0.0` 启动，进程内无法可靠获知 uvicorn 的真实 bind 地址；本项目通过「收敛为唯一受控入口 + 文档不再出现直启命令」来消除该绕过面。这是审查建议的方案。

### R5-P1-02：开启 Bearer 认证后网页前端无法调用 API

**根因**：认证中间件拦截所有 `/api/*`，但前端 `app.js` / `prediction.js` 的 `fetch` 不带任何凭据，导致开启认证后页面所有数据接口 401。

**修复**（新增 `app/auth.py` + 改 `app/main.py` + 前端）：
- 浏览器访问模式：`POST /api/auth/login {token}` 用同一 token 换取**服务端会话**，下发 `HttpOnly + SameSite=Strict` Cookie（`API_AUTH_COOKIE_SECURE=1` 时加 `Secure`）；`/api/auth/logout` 注销；`/api/auth/status` 查询。**长期 token 不写入前端源码**。
- 中间件：`/api/*`（除 `/api/auth/*` 与 `/api/health`）接受 **Bearer（外部 API）或 有效会话 Cookie（网页）** 任一；写操作（POST/PUT/DELETE/PATCH）额外做**同源 Origin/Referer 校验**（CSRF 辅助）；`OPTIONS` 预检一律放行（不被认证中间件提前拦截）。
- 前端 `app.js`：`api()/post()` 改走 `authFetch()`——携带 `credentials:"same-origin"`，遇 401 弹窗输入 token→`/api/auth/login`→重试一次。`prediction.js` 同理改用 `pfetch()`（4 处 fetch）。

**验收/测试**（真实 TestClient HTTP）：
- 认证关闭 → 原有 API 正常；认证开启无 token → 401；错误 token → 401；正确 Bearer → 200；
- 登录会话流程：未登录 401 → 登录 → 200 → 登出 → 401；
- 非 API 页面 `/` 不被拦截（HTML 壳）；`OPTIONS` 预检非 401；写操作跨域 Origin → 403；`/api/auth/status` 反映登录态。

### R5-P1-03：共形校准 finalizer 失败仍然静默放行

**根因**：`conformal.widen_targets` 里 `try: finalize ... except: pass`；`service.py` 无论校准是否真正成功都标 `conformal_calibrated`。扩张后的区间可能越过涨跌停带。

**修复**：
- 重写 `app/prediction/calibration/conformal.py::widen_targets` 为 **fail-closed**：
  - `current_close is None` → 抛 `CalibrationError`；
  - 无 `rule` 且无法由 `code+current_close` 构建 → 抛 `CalibrationError`；
  - 扩张 P10/P90 后经 `finalize_targets` 重新施加涨跌停裁剪 + LOW≤CLOSE≤HIGH 一致性；
  - 再做严格校验（有限性 / 单调性 / 价格带 / interval 字段一致），任一不通过抛 `CalibrationError`。
- `app/prediction/service.py`：捕获 `widen_targets` 异常 → **回退已验证的名义 targets**，标 `interval_type="nominal_uncalibrated"` + `calibration_rejected_reason`，**绝不把未验证扩张区间标为 `conformal_calibrated`**。

**验收/测试**：缺规则/缺现价/finalize 异常均抛 `CalibrationError`；主板/创业板/科创板/北交所四板块成功路径均落在各自涨跌停带内且满足一致性；自检更新 `P2-09 widen_targets` 用例并新增「缺规则必须拒绝校准」。

---

## 3. P2 问题整改详情

### R5-P2-01：数据摘要漏掉 pct_chg；失败返回空串
- `persistence.py` 新增 `MODEL_INPUT_COLUMNS=(date,open,high,low,close,volume,amount,pct_chg)`；`_data_digest` 覆盖全部输入列，**失败返回 None**（不再返回 ""）。
- `build_fingerprint`：摘要失败 → `data_digest="ERR:<uuid>"` + `data_digest_status="error"`，唯一哨兵值**强制 cache miss**（不复用旧模型）；manifest 记录 `data_digest_status`；`load_bundle` 遇 `data_digest_status=="error"` 直接拒绝加载。
- 测试：改 `pct_chg` 指纹必变；摘要失败两次指纹不同（cache miss）；`MODEL_INPUT_COLUMNS` 含 `pct_chg`。

### R5-P2-02：模型指纹未覆盖特征实现版本
- `build_fingerprint` 新增：`feature_schema_version`（`feature_engineering.FEATURE_SCHEMA_VERSION="v2"`）、`feature_implementation_hash`（`feature_engineering.py` 源码 SHA-256 前 16 位）、`math_feature_implementation_hash`（`math_features.py` 源码 SHA-256）。改特征公式但不改列名也会触发重训。
- 测试：实现哈希非 "na" 且同源稳定；`feature_schema_version=="v2"`。

### R5-P2-03：Compare 重训失败可能静默复用旧模型 / result_quality 无条件 complete
- `compare.py` 新增 `model_train_state`（每模型 `train_status/trained_until/stale_days/last_error`）与 `model_train_counts`；重训失败时：有旧模型 → 标 `stale`（记 stale_days/last_error），无旧模型 → `unavailable`；**不再静默**。
- `result_quality` 按模型健康度降级：全不可用→`degraded`；部分缺失/陈旧→`partial`；再叠加覆盖率/成功率/规则近似。`ml_train_count` 语义标注为「训练批次数」。
- 测试：模拟 lightgbm 先成功后失败（stale）、xgboost 始终失败（unavailable），断言状态与 `result_quality∈{partial,degraded}`、`ml_train_count_semantics` 存在。

### R5-P2-04：HMM mapping_confidence 数值不可靠
- `math_features.py`：列 `mf_hmm_mapping_confidence` → **`mf_hmm_mapping_similarity`**；**首次拟合（无 previous_profile）不再输出 1.0，保持 NaN**；匹配距离对 mean/vol 做**标准化**后计算，输出 `1/(1+cost/6)` 的相似度分数（语义明确，非"置信度"）；仍按波动率排序保证对隐状态编号的**置换不变性**。
- 测试：列已改名（旧名不存在）；首拟合相似度为 NaN。

### R5-P2-05：后端共形校准结果未在预测前端展示
- `web/static/js/prediction.js`：结果表新增「名义收盘 P10/P50/P90」「校准后收盘 P10/P50/P90」「区间类型」列；显示 `interval_type`（共形校准 / 名义(未校准) / 名义）；校准被拒时展示 `calibration_rejected_reason`；页脚文案随区间类型动态，禁止把未校准标为已校准。

### R5-P2-06：CI 没有覆盖实际可选 ML 模型依赖
- `.github/workflows/ci.yml` 拆为：**Core CI**（`core-syntax-and-selftest` + `core-pytest`，主依赖；可选 ML 分支显式 SKIP）+ **ML Integration CI**（`ml-integration`，安装 `requirements-prediction.txt`，跑 ARIMA/GARCH/HMM/LGBM/XGB/融合/Compare，并**断言自检零 SKIP**、打印各库版本）。未执行的模型测试不会被谎报为已通过。

### R5-P2-07：API 认证缺少真实 HTTP 集成测试
- 新增 `tests/test_round5_auth_and_model.py::TestApiAuthIntegration`，用 FastAPI `TestClient` 真实走 HTTP：认证关闭/开启、无 token/错 token/正确 token、会话登录登出、非 API 页面、OPTIONS 预检、CSRF 跨域、auth/status。配套 `TestStartupValidation` 用 subprocess 真实跑 `app.server` 验证启动拒绝/放行。

### R5-P2-08：任务去重键简单字符串拼接
- `service.py`：去重键改为**规范化 JSON（kind + 保类型的 args，含 null/bool/int/float/str/list 编码）→ SHA-256**；规避 `("a|b","c")` 与 `("a","b|c")` 碰撞；区分 None/""/0/"0"。调用方改为传原始类型实参（不再 `x or ""`）。
- 测试：类型可区分、语义稳定、旧拼接碰撞已消除、kind 隔离。

---

## 4. 变更文件清单

**新增**
- `app/auth.py`（认证与会话：启动校验、会话存储、Bearer/Cookie 鉴权、CSRF/预检辅助）
- `app/server.py`（受控启动入口，内置监听地址安全校验）
- `tests/test_round5_auth_and_model.py`（P1/P2 回归测试）
- `docs/stage2/code-review-remediation-report-round5.md`（本文件）

**修改**
- `app/main.py`（认证中间件重写 + `/api/auth/*` 端点 + 启动校验）
- `app/prediction/calibration/conformal.py`（fail-closed 重写）
- `app/prediction/service.py`（去重键 + 校准 fail-closed 回退 + 原始类型实参）
- `app/prediction/models/persistence.py`（MODEL_INPUT_COLUMNS / 摘要 fail-closed / 特征实现哈希）
- `app/prediction/feature_engineering.py`（FEATURE_SCHEMA_VERSION=v2）
- `app/prediction/models/math_features.py`（mapping_similarity + 首拟合 NaN + 标准化）
- `app/prediction/backtest/compare.py`（模型级训练状态 + result_quality 降级）
- `web/static/js/app.js`、`web/static/js/prediction.js`（认证 fetch + 校准展示）
- `run.sh`、`README.md`、`.env.example`（受控入口 + 会话配置文档）
- `.github/workflows/ci.yml`（Core CI + ML Integration CI）
- `scripts/prediction_selftest.py`、`tests/test_p2_fixtures.py`（契约更新：widen_targets 需 rule+close；HMM 列改名）

---

## 5. 自检结果（实际执行，未编造）

| 项目 | 命令 | 结果 |
|---|---|---|
| Python 语法 | 对 `app/ scripts/ tests/` 全部 .py 做 `ast.parse` | **0 错误** |
| JS 语法 | `node --check web/static/js/app.js prediction.js` | **OK** |
| pytest（全量） | `PREDICTION_ENABLED=1 pytest tests/ -q` | **53 passed**（含新增 round5 认证/启动/共形/指纹/Compare/HMM/去重 22 项） |
| prediction_selftest | `PREDICTION_ENABLED=1 python scripts/prediction_selftest.py` | **PASS=66 FAIL=0 SKIP=8** |
| ML Integration | 见下 | 见下 |

**SKIP=8 说明（诚实）**：本地自检环境未安装可选统计/ML 库（statsmodels/arch/hmmlearn/lightgbm/xgboost），故 8 项可选模型用例 SKIP（ARIMA、GARCH/EGARCH、HMM、LightGBM、XGBoost、融合、Compare 可选路径、数学特征计算）。这些**不是 FAIL**，且在新增的 **ML Integration CI** 中会安装 `requirements-prediction.txt` 后执行，并断言「零 SKIP」，避免把未执行测试谎报为通过。

**ML Integration 本地尝试**：见 §6。

---

## 6. 诚实说明与遗留

1. **GitHub Actions 无法在本地实际触发**。本报告仅能提供 Core CI 的等价本地执行结果（语法/pytest/selftest 全绿）。ML Integration Job 的等价本地运行见下方"本地 ML 尝试"。
2. **本地 ML 尝试（诚实记录）**：尝试在虚拟环境安装 requirements-prediction.txt（arm64）。因 xgboost 3.2.0 在 arm64 的 pip wheel 会额外拉取 nvidia-nccl-cu12（约 336MB）等大体积依赖，下载耗时过长，本地 ML 集成未执行完成，故本报告不将任何 ML 用例写成 PASS；该分支由新增的 ML Integration CI 覆盖（安装依赖后断言零 SKIP）。prediction_selftest 本地实跑结果为 PASS=66 FAIL=0 SKIP=8（SKIP=8 即 ML 可选用例，均为未安装依赖而非失败）。
3. **`app/server.py` 受控入口**是消除 P1-01 绕过面的关键；但无法从进程内强制阻止他人手工 `uvicorn --host 0.0.0.0` 绕过（Python ASGI 层拿不到真实 bind 地址）。已在文档层移除直启命令。
4. **P2-04 置换不变性**由"按状态条件波动率排序"结构性保证；纯函数级置换单元测试需 hmmlearn，本地无依赖时以"首拟合 NaN + 列改名"覆盖，完整数值路径由 ML Integration CI 覆盖。
5. 本次修复未改变主系统默认行为（`PREDICTION_ENABLED=0` / `AGENT_ENABLED=0` / `API_AUTH_ENABLED=0` 时行为与之前一致）。

---

## 7. 提交信息

- 分支：`main`
- 内容：R5-P1-01/02/03 + R5-P2-01/02/03/04/05/06/07/08 全部修复
- 自检：pytest 53 passed；prediction_selftest PASS=66 FAIL=0 SKIP=8；Python/JS 语法检查通过
- 说明：ML 可选依赖分支由新增 ML Integration CI 覆盖（断言零 SKIP）
