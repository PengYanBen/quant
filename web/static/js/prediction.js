// 预测中心（P2-01 重构）：统一入口 + 六周期矩阵 + 数据可信度 + 历史追踪三标签页
// 全部使用真实后端数据，无静态模拟。
(function () {
  "use strict";
  const API = "/api/prediction";
  let SEL = [];                 // 已选股票代码
  let HZCFG = [];               // 周期配置（来自后端 /horizons）
  let DEF = ["T+1", "T+3", "T+5"]; // 默认可见周期
  let RESULT = null;            // 最近一次运行结果
  let activeTab = "records";

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
  function isNum(x) { return x != null && x !== "" && !Number.isNaN(Number(x)); }
  function pct(x) { return isNum(x) ? (Number(x) * 100).toFixed(1) + "%" : "-"; }
  function fmt2(x) { return isNum(x) ? Number(x).toFixed(2) : "-"; }
  function signCls(x) { return isNum(x) ? (Number(x) > 0 ? "p-up" : (Number(x) < 0 ? "p-down" : "")) : ""; }
  function hasEcharts() { return typeof echarts !== "undefined"; }
  function modeLabel(m) { return m === "strict_point_in_time" ? "严格历史模拟" : "当前模型回看"; }
  function badge(t, cls) { return '<span class="pc-badge ' + cls + '">' + esc(t) + '</span>'; }
  function modeBadge(m) { return m === "strict_point_in_time" ? badge("严格历史模拟", "b-blue") : badge("当前模型回看", "b-warn"); }
  function dqBadge(dq) { if (!dq) return badge("数据未知", "b-mut"); return dq.ok === true ? badge("数据正常", "b-ok") : badge("数据异常", "b-err"); }
  function _localToday() { const d = new Date(), p = n => String(n).padStart(2, "0"); return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()); }
  function fmtTime(ts) { if (!ts) return "-"; const d = new Date(ts * 1000), p = n => String(n).padStart(2, "0"); return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) + " " + p(d.getHours()) + ":" + p(d.getMinutes()); }

  async function _plogin() {
    const t = window.prompt("该站点已启用访问认证，请输入访问令牌(API Token)：");
    if (!t) throw new Error("未提供访问令牌");
    const r = await fetch("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json" }, credentials: "same-origin", body: JSON.stringify({ token: t }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok || !j.ok) throw new Error(j.error || "登录失败");
  }
  async function pfetch(url, opts) {
    opts = opts || {}; opts.credentials = "same-origin";
    let r = await fetch(url, opts);
    if (r.status === 401) { await _plogin(); r = await fetch(url, opts); }
    return r;
  }

  // ===================== 初始化 =====================
  document.addEventListener("DOMContentLoaded", pcInit);
  async function pcInit() {
    const d = $("pcDate"); if (d && !d.value) d.value = _localToday();
    try {
      const r = await pfetch(API + "/horizons").then(x => x.json());
      HZCFG = r.horizons || []; DEF = (r.default_visible && r.default_visible.length) ? r.default_visible : DEF;
      renderHorizons();
    } catch (e) {
      $("pcHorizons").innerHTML = '<span class="muted tiny">周期配置加载失败：' + esc(e.message) + '</span>';
    }
    try { const h = await pfetch(API + "/health").then(x => x.json()); if (h && h.max_stocks) $("pcLimitHint").textContent = "单次最多 " + h.max_stocks + " 只"; } catch (e) {}
    pcModeNote();
    renderChips();
    pcLoadTab();
  }
  function renderHorizons() {
    $("pcHorizons").innerHTML = HZCFG.map(function (h) {
      return '<label><input type="checkbox" value="' + esc(h.horizon_id) + '" ' + (DEF.indexOf(h.horizon_id) >= 0 ? "checked" : "") + '> ' + esc(h.display_name || h.horizon_id) + '</label>';
    }).join("") || '<span class="muted tiny">无可用周期</span>';
  }

  // ===================== 标的 =====================
  window.pcAddCodes = function () {
    const raw = ($("pcCodesInput").value || "").trim(); if (!raw) return;
    raw.split(/[,，\s]+/).forEach(function (c) { c = c.trim(); if (/^\d{6}$/.test(c) && SEL.indexOf(c) < 0) SEL.push(c); });
    $("pcCodesInput").value = ""; renderChips();
  };
  window.pcRemove = function (c) { SEL = SEL.filter(x => x !== c); renderChips(); };
  function renderChips() {
    const box = $("pcSelected");
    if (!SEL.length) { box.innerHTML = '<span class="muted tiny">未选择标的</span>'; return; }
    box.innerHTML = SEL.map(c => '<span class="pc-chip">' + esc(c) + ' <a onclick="pcRemove(\'' + esc(c) + '\')">✕</a></span>').join("");
  }
  function addMany(codes) { let n = 0; codes.forEach(function (c) { if (/^\d{6}$/.test(c) && SEL.indexOf(c) < 0) { SEL.push(c); n++; } }); renderChips(); return n; }
  window.pcLoadPool = async function () {
    try { const r = await pfetch("/api/universe").then(x => x.json()); const n = addMany((r.rows || []).map(x => String(x.code))); $("pcDateNote").textContent = "已载入核心自选池 " + n + " 只"; }
    catch (e) { $("pcDateNote").textContent = "载入自选池失败：" + e.message; }
  };
  window.pcLoadGainers = async function () {
    try { const r = await pfetch("/api/market/overview").then(x => x.json()); const n = addMany((r.top_gainers || []).map(x => String(x.code))); $("pcDateNote").textContent = "已载入今日涨幅榜 " + n + " 只"; }
    catch (e) { $("pcDateNote").textContent = "载入涨幅榜失败：" + e.message; }
  };

  // ===================== 日期 / 模式 =====================
  window.pcSetDate = async function (which) {
    const code = SEL[0] || "600000";
    try {
      const r = await pfetch(API + "/available-dates?code=" + encodeURIComponent(code)).then(x => x.json());
      if (r.ok && r.dates && r.dates.length) {
        const ds = r.dates;
        let v = ds[ds.length - 1];
        if (which === "yesterday") v = ds.length >= 2 ? ds[ds.length - 2] : ds[ds.length - 1];
        $("pcDate").value = v; $("pcDate").min = r.min_date || ""; $("pcDate").max = r.max_date || "";
        const cal = r.calendar || {};
        $("pcDateNote").textContent = "可用范围 " + r.min_date + "~" + r.max_date + "（最近交易日 " + r.latest + "）；交易日历 " + (cal.source || "未知") + (cal.authoritative ? "" : "（非权威，严格模式将拒绝）");
      }
    } catch (e) { $("pcDateNote").textContent = "读取可用日期失败：" + e.message; }
  };
  window.pcModeNote = function () {
    const m = $("pcMode").value;
    $("pcModeNote").textContent = m === "strict_point_in_time"
      ? "严格历史模拟：仅使用基准日之前已成熟样本、按交易日历对齐，避免未来函数；若数据/日历/样本不满足 PIT 门禁，结果会标注「严格验证失败」而非通过。"
      : "当前模型回看：使用截至最新的历史收益经验分布，可能包含基准日之后数据，非严格历史回测；概率为历史样本频率，非当前状态条件概率。";
  };

  // ===================== 运行 =====================
  window.pcRun = async function () {
    const codes = SEL.slice();
    if (!codes.length) { alert("请先添加至少一个股票代码"); return; }
    const hs = [].slice.call(document.querySelectorAll("#pcHorizons input:checked")).map(x => x.value);
    if (!hs.length) { alert("请至少选择一个预测周期"); return; }
    const date = $("pcDate").value || _localToday(), mode = $("pcMode").value;
    window._pcT0 = Date.now();
    $("pcRunBtn").disabled = true;
    $("pcStatus").textContent = "提交任务…";
    $("pcProgressBar").style.width = "0%"; $("pcProgressText").textContent = "提交任务…";
    $("pcSummary").innerHTML = "";
    $("pcResults").innerHTML = '<div class="muted tiny">计算中…</div>';
    $("pcCharts").style.display = "none";
    try {
      const r = await pfetch(API + "/multi-horizon/task", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ symbols: codes, base_date: date, horizons: hs, prediction_mode: mode }) }).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "提交失败");
      const result = await pcPoll(r.task_id);
      $("pcProgressBar").style.width = "100%";
      renderSummary(result);
      renderResults(result);
    } catch (e) {
      $("pcStatus").textContent = "失败：" + e.message;
      $("pcResults").innerHTML = '<div class="p-down">预测失败：' + esc(e.message) + '</div>';
    } finally { $("pcRunBtn").disabled = false; }
  };
  async function pcPoll(tid) {
    const t0 = Date.now();
    while (Date.now() - t0 < 300000) {
      const r = await pfetch(API + "/multi-horizon/task/" + tid).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "任务查询失败");
      const st = r.status, pr = r.progress || {};
      if (st === "done") { $("pcStatus").textContent = "完成"; setProgress(100, pr); return r.result; }
      if (st === "error") throw new Error(r.error || "任务失败");
      if (["interrupted", "cancelled", "rejected"].indexOf(st) >= 0) throw new Error("任务已终止(" + st + ")");
      setProgress(pr.percent, pr);
      $("pcStatus").textContent = "运行中 " + (pr.percent != null ? pr.percent + "%" : "…");
      await new Promise(res => setTimeout(res, 1200));
    }
    throw new Error("任务超时");
  }
  function setProgress(p, pr) {
    if (p != null) $("pcProgressBar").style.width = p + "%";
    let t = (p != null ? "进度 " + p + "%" : "就绪");
    if (pr && pr.completed != null && pr.total) t += "（" + pr.completed + "/" + pr.total + "）";
    if (pr && pr.elapsed != null) t += " · 已耗时 " + pr.elapsed + "s";
    if (pr && pr.current_stock) t += " · 当前 " + pr.current_stock + (pr.current_horizon ? " " + pr.current_horizon : "");
    $("pcProgressText").textContent = t;
  }

  // ===================== 结果渲染 =====================
  function renderSummary(r) {
    const rows = r.results || [];
    const okStocks = rows.filter(e => !e.error).length, fail = rows.length - okStocks;
    let cells = 0, okCells = 0;
    rows.forEach(e => Object.keys(e.horizons || {}).forEach(k => { const x = e.horizons[k]; cells++; if (x && x.model_status === "ok") okCells++; }));
    const elapsed = window._pcT0 ? ((Date.now() - window._pcT0) / 1000).toFixed(1) : "-";
    const chip = (k, v, c) => '<span class="pc-chip"><span class="muted tiny">' + k + '</span> <b class="' + (c || "") + '">' + v + '</b></span>';
    $("pcSummary").innerHTML = '<div style="display:flex;flex-wrap:wrap;gap:8px">' +
      chip("股票(成功/总)", okStocks + "/" + rows.length, fail ? "p-down" : "p-up") +
      chip("周期数", (r.horizons || []).length) +
      chip("结果单元(ok/总)", okCells + "/" + cells, okCells < cells ? "p-down" : "p-up") +
      chip("模式", modeLabel(r.mode)) +
      chip("严格PIT", r.is_strict_backtest ? "通过" : "否", r.is_strict_backtest ? "p-up" : "muted") +
      chip("耗时", elapsed + "s") +
      chip("来源", r.reused ? "复用已有快照" : "新计算") +
      '</div>';
  }

  function rowStatusBadge(x, mode) {
    if (!x) return badge("无数据", "b-mut");
    if (x.model_status === "insufficient_training_data") return badge("数据不足", "b-warn");
    if (x.model_status === "error") return badge("模型降级", "b-err");
    if (x.model_status === "ok") {
      if (mode === "strict_point_in_time") return x.is_strict_backtest ? badge("严格PIT通过", "b-ok") : badge("严格验证失败", "b-err");
      return badge("非严格回看", "b-warn");
    }
    return badge(x.model_status || "?", "b-mut");
  }

  function renderRow(hid, x) {
    x = x || {};
    const ok = x.model_status === "ok" && x.expected_return != null;
    const extraCls = (DEF.indexOf(hid) < 0) ? " pc-extra" : "";
    let c = '<td>' + esc(hid) + '</td><td>' + esc(x.target_date || "-") + '</td>';
    if (ok) {
      c += '<td class="num ' + signCls(x.expected_return) + '">' + pct(x.expected_return) + '</td>' +
        '<td class="num">' + pct(x.prob_up) + '</td>' +
        '<td class="num">' + pct(x.ret_lower) + ' ~ ' + pct(x.ret_upper) + '</td>' +
        '<td class="num">' + fmt2(x.predicted_target_price) + '</td>' +
        '<td class="num">' + pct(x.expected_mfe) + ' / ' + pct(x.expected_mae) + '</td>' +
        '<td class="num">' + fmt2(x.confidence_score) + '</td>' +
        '<td class="num">' + (x.sample_count != null ? x.sample_count : "-") + '</td>' +
        '<td>' + (x.calibration_applied ? badge("已校准", "b-ok") : badge("未校准", "b-mut")) + '</td>' +
        '<td>' + dqBadge(x.data_quality) + '</td>' +
        '<td>' + rowStatusBadge(x, RESULT.mode) + '</td>';
    } else {
      const reason = x.error || x.model_status || "不可用";
      c += '<td class="num">N/A</td><td class="num">N/A</td><td class="num">N/A</td><td class="num">N/A</td><td class="num">N/A</td><td class="num">N/A</td>' +
        '<td class="num">' + (x.sample_count != null ? x.sample_count : "-") + '</td>' +
        '<td>' + badge("未校准", "b-mut") + '</td><td>' + dqBadge(x.data_quality) + '</td>' +
        '<td>' + rowStatusBadge(x, RESULT.mode) + ' <span class="muted tiny" title="' + esc(reason) + '">ⓘ</span></td>';
    }
    return '<tr class="' + extraCls + '">' + c + '</tr>';
  }

  function buildStockCard(entry) {
    const keys = Object.keys(entry.horizons || {});
    if (entry.error && !keys.length) {
      return '<div class="pc-stock"><div class="pc-stock-h"><span class="nm">' + esc(entry.code) + '</span>' + badge("数据不可用", "b-err") + '</div><div class="p-down tiny">' + esc(entry.error || "") + '</div></div>';
    }
    const order = (RESULT.horizons && RESULT.horizons.length) ? RESULT.horizons : keys;
    const f = entry.horizons[order[0]] || {};
    let h = '<div class="pc-stock"><div class="pc-stock-h">' +
      '<span class="nm">' + esc(entry.name || entry.code) + ' <span class="muted" style="font-weight:400">' + esc(entry.code) + '</span></span>' +
      '<span class="muted tiny">基准日 ' + esc(entry.base_date || "-") + '</span>' +
      '<span class="tiny">现价 ' + fmt2(f.current_close) + '</span>' +
      modeBadge(RESULT.mode) + dqBadge(f.data_quality) + '</div>';
    h += '<div class="pc-matrix-wrap"><table class="pc-table"><thead><tr>' +
      '<th>周期</th><th>目标日</th><th class="num">预期收益P50</th><th class="num">上涨频率</th><th class="num">收益区间P10~P90</th>' +
      '<th class="num">目标价P50</th><th class="num">风险 MFE/MAE</th><th class="num">稳定度</th><th class="num">样本数</th>' +
      '<th>校准</th><th>数据质量</th><th>模型/模式状态</th></tr></thead><tbody>';
    order.forEach(hid => { h += renderRow(hid, entry.horizons[hid]); });
    h += '</tbody></table></div>';
    const extras = order.filter(hid => DEF.indexOf(hid) < 0);
    if (extras.length) h += '<div style="margin-top:8px"><button class="btn" onclick="pcToggleExtra(this)" data-open="0">展开全部周期（+' + extras.length + '）</button></div>';
    h += '<div class="pc-note">统计基线 <b>historical_return_baseline</b> · 历史收益经验分布 · 数据截止 ' + esc(f.training_cutoff_date || "-") + ' · ' + (f.calibration_applied ? "区间已共形校准(样本外)" : "区间未校准(名义P10–P90)") + '。注意：上涨频率为<b>历史样本无条件频率</b>，非当前行情条件概率；稳定度为启发式<b>统计稳定度</b>，非校准置信度。</div>';
    h += '</div>';
    return h;
  }

  window.pcToggleExtra = function (btn) {
    const open = btn.getAttribute("data-open") === "1";
    const card = btn.closest(".pc-stock");
    [].slice.call(card.querySelectorAll(".pc-extra")).forEach(tr => { tr.style.display = open ? "none" : "table-row"; });
    btn.setAttribute("data-open", open ? "0" : "1");
    btn.textContent = open ? "展开全部周期" : "收起";
  };

  function renderResults(r) {
    RESULT = r;
    const rows = r.results || [];
    $("pcResultMeta").textContent = "模式：" + modeLabel(r.mode) + " · 基准日 " + (r.base_date || "-") + " · " + (r.reused ? "复用已有快照" : "新计算") + " · " + ((r.horizons || []).length) + " 个周期";
    if (!rows.length) { $("pcResults").innerHTML = '<div class="muted tiny">无结果</div>'; $("pcCharts").style.display = "none"; return; }
    $("pcResults").innerHTML = rows.map(buildStockCard).join("");
    const okStocks = rows.filter(e => !e.error && e.horizons && Object.keys(e.horizons).length);
    $("pcChartStock").innerHTML = okStocks.map(e => '<option value="' + esc(e.code) + '">' + esc((e.name || "") + " " + e.code) + '</option>').join("") || '<option value="">无可用标的</option>';
    $("pcCharts").style.display = "block";
    pcRenderCharts();
  }

  // ===================== 图表（真实数据） =====================
  window.pcRenderCharts = function () {
    const code = $("pcChartStock").value;
    const rows = (RESULT && RESULT.results) || [];
    const entry = rows.filter(e => String(e.code) === String(code))[0];
    const els = ["pcChartRet", "pcChartProb", "pcChartRange"].map($);
    if (!entry || !entry.horizons) { els.forEach(el => el.innerHTML = '<div class="muted tiny">无数据</div>'); return; }
    if (!hasEcharts()) { els.forEach(el => el.innerHTML = '<div class="muted tiny">图表库未加载</div>'); return; }
    const order = (RESULT.horizons && RESULT.horizons.length) ? RESULT.horizons : Object.keys(entry.horizons);
    const cats = order, ret = [], prob = [], lo = [], span = [], p50 = [];
    order.forEach(hid => {
      const x = entry.horizons[hid] || {};
      if (x.model_status === "ok" && x.expected_return != null) {
        ret.push(+(x.expected_return * 100).toFixed(2)); prob.push(+(x.prob_up * 100).toFixed(1));
        lo.push(+(x.ret_lower * 100).toFixed(2)); span.push(+((x.ret_upper - x.ret_lower) * 100).toFixed(2)); p50.push(+(x.expected_return * 100).toFixed(2));
      } else { ret.push(null); prob.push(null); lo.push(null); span.push(null); p50.push(null); }
    });
    const ax = { color: "#8b97a8" }, grid = { left: 48, right: 16, top: 40, bottom: 28 }, titleColor = "#c9d1d9";
    function init(el) { if (!el._c) el._c = echarts.init(el, "dark"); return el._c; }
    init(els[0]).setOption({ backgroundColor: "transparent", title: { text: "预期收益率(%) · 按周期", left: "center", textStyle: { color: titleColor, fontSize: 12, fontWeight: "normal" } }, tooltip: { trigger: "axis" }, grid: grid, xAxis: { type: "category", data: cats, axisLabel: ax }, yAxis: { type: "value", axisLabel: ax, splitLine: { lineStyle: { color: "rgba(148,163,184,.15)" } } }, series: [{ type: "bar", data: ret.map(v => ({ value: v, itemStyle: { color: v == null ? "#475569" : (v >= 0 ? "#22c55e" : "#ef4444") } })) }] }, true);
    init(els[1]).setOption({ backgroundColor: "transparent", title: { text: "历史样本上涨频率(%)", left: "center", textStyle: { color: titleColor, fontSize: 12, fontWeight: "normal" } }, tooltip: { trigger: "axis" }, grid: grid, xAxis: { type: "category", data: cats, axisLabel: ax }, yAxis: { type: "value", max: 100, axisLabel: ax, splitLine: { lineStyle: { color: "rgba(148,163,184,.15)" } } }, series: [{ type: "bar", data: prob, itemStyle: { color: "#3b82f6" } }] }, true);
    init(els[2]).setOption({ backgroundColor: "transparent", title: { text: "收益区间(P10~P90) 与 P50", left: "center", textStyle: { color: titleColor, fontSize: 12, fontWeight: "normal" } }, tooltip: { trigger: "axis" }, legend: { data: ["区间下沿", "收益区间", "P50"], top: 20, textStyle: ax }, grid: grid, xAxis: { type: "category", data: cats, axisLabel: ax }, yAxis: { type: "value", axisLabel: ax, splitLine: { lineStyle: { color: "rgba(148,163,184,.15)" } } }, series: [
      { name: "区间下沿", type: "bar", stack: "r", data: lo, itemStyle: { color: "transparent" }, silent: true },
      { name: "收益区间", type: "bar", stack: "r", data: span, itemStyle: { color: "rgba(59,130,246,.55)" } },
      { name: "P50", type: "line", data: p50, itemStyle: { color: "#eab308" }, lineStyle: { width: 1 }, symbol: "circle", symbolSize: 6 }
    ] }, true);
    els.forEach(el => { try { el._c.resize(); } catch (e) {} });
  };

  // ===================== 历史追踪 =====================
  window.pcTab = function (name) {
    activeTab = name;
    [].slice.call(document.querySelectorAll(".pc-tab")).forEach(b => b.classList.toggle("active", b.getAttribute("data-tab") === name));
    pcLoadTab();
  };
  window.pcLoadTab = async function () {
    const body = $("pcTabBody"), status = $("pcTabStatus");
    const sym = ($("pcFilterSymbol").value || "").trim(), mode = $("pcFilterMode").value || "";
    status.textContent = "加载中…";
    try {
      if (activeTab === "records") await loadRecords(body, sym, mode);
      else if (activeTab === "outcomes") await loadOutcomes(body, sym, mode);
      else await loadEval(body, mode);
      status.textContent = "";
    } catch (e) { status.textContent = "加载失败：" + e.message; body.innerHTML = '<div class="p-down tiny">' + esc(e.message) + '</div>'; }
  };

  async function loadRecords(body, sym, mode) {
    const q = new URLSearchParams({ page: "1", page_size: "200" });
    if (sym) q.set("symbol", sym); if (mode) q.set("mode", mode);
    const r = await pfetch(API + "/multi-horizon/records?" + q.toString()).then(x => x.json());
    if (!r.ok) throw new Error(r.error || "查询失败");
    const items = r.items || [];
    if (!items.length) { body.innerHTML = '<div class="muted tiny">暂无预测记录。运行一次预测后会自动记录快照。</div>'; return; }
    let h = '<div class="muted tiny" style="margin-bottom:6px">共 ' + r.total + ' 条（显示 ' + items.length + '）</div>';
    h += '<div class="pc-matrix-wrap"><table class="pc-table"><thead><tr><th>记录时间</th><th>代码</th><th>名称</th><th>周期</th><th>基准日</th><th>目标日</th><th class="num">预期收益P50</th><th class="num">上涨频率</th><th>模式</th><th>状态</th></tr></thead><tbody>';
    items.forEach(it => {
      h += '<tr><td>' + esc(fmtTime(it.created)) + '</td><td>' + esc(it.symbol) + '</td><td>' + esc(it.name || "") + '</td><td>' + esc(it.horizon) + '</td><td>' + esc(it.base_date || "") + '</td><td>' + esc(it.target_date || "-") + '</td><td class="num ' + signCls(it.expected_return) + '">' + (it.expected_return != null ? pct(it.expected_return) : "N/A") + '</td><td class="num">' + (it.prob_up != null ? pct(it.prob_up) : "-") + '</td><td>' + modeBadge(it.prediction_mode) + '</td><td>' + (it.is_strict_backtest ? badge("严格通过", "b-ok") : badge(it.prediction_mode === "strict_point_in_time" ? "严格未通过" : "非严格", "b-warn")) + '</td></tr>';
    });
    h += '</tbody></table></div>';
    body.innerHTML = h;
  }

  async function loadOutcomes(body, sym, mode) {
    const q1 = new URLSearchParams({ limit: "300" }); if (sym) q1.set("symbol", sym); if (mode) q1.set("mode", mode);
    const res = await Promise.all([
      pfetch(API + "/outcomes?" + q1.toString()).then(x => x.json()),
      pfetch(API + "/multi-horizon/pending?limit=300").then(x => x.json())
    ]);
    const outs = res[0].outcomes || [], pend = res[1].pending || [];
    const seen = {}, list = [];
    outs.forEach(o => { seen[o.prediction_id] = 1; list.push({ kind: "outcome", o: o }); });
    pend.forEach(p => {
      if (seen[p.prediction_id]) return;
      if (sym && String(p.symbol) !== sym) return;
      if (mode && p.prediction_mode !== mode) return;
      list.push({ kind: "pending", p: p });
    });
    if (!list.length) { body.innerHTML = '<div class="muted tiny">暂无兑现记录。预测到期后点「结算已到期 → 兑现」生成真实兑现；未到期记录会以 Pending 显示。</div>'; return; }
    const today = _localToday();
    list.sort((a, b) => String((b.o || b.p).base_date).localeCompare(String((a.o || a.p).base_date)));
    let h = '<div class="pc-matrix-wrap"><table class="pc-table"><thead><tr><th>代码</th><th>周期</th><th>基准日</th><th>目标日</th><th>状态</th><th class="num">预测收益</th><th class="num">实际收益</th><th class="num">预测误差</th><th>方向</th><th>模式</th><th>来源</th></tr></thead><tbody>';
    list.forEach(v => {
      if (v.kind === "outcome") {
        const o = v.o, st = o.outcome_status; let sb, cls;
        if (st === "settled") { sb = "已兑现"; cls = "b-ok"; }
        else if (String(st).indexOf("retryable") === 0 || st === "no_data" || st === "missing_bar") { sb = "待数据(可重试)"; cls = "b-warn"; }
        else { sb = st || "?"; cls = "b-mut"; }
        h += '<tr><td>' + esc(o.symbol) + '</td><td>' + esc(o.horizon) + '</td><td>' + esc(o.base_date || "") + '</td><td>' + esc(o.target_date || "-") + '</td><td>' + badge(sb, cls) + '</td><td class="num">' + (o.pred_return != null ? pct(o.pred_return) : "-") + '</td><td class="num ' + signCls(o.actual_return) + '">' + (o.actual_return != null ? pct(o.actual_return) : "-") + '</td><td class="num">' + (o.pred_error != null ? pct(o.pred_error) : "-") + '</td><td>' + (o.direction_correct === true ? '<span class="p-up">✔</span>' : (o.direction_correct === false ? '<span class="p-down">✘</span>' : '-')) + '</td><td>' + modeBadge(o.prediction_mode) + '</td><td class="tiny">' + esc(o.data_source || "-") + '</td></tr>';
      } else {
        const p = v.p, due = p.target_date && p.target_date <= today;
        h += '<tr><td>' + esc(p.symbol) + '</td><td>' + esc(p.horizon) + '</td><td>' + esc(p.base_date || "") + '</td><td>' + esc(p.target_date || "-") + '</td><td>' + badge(due ? "待结算" : "Pending(未到期)", due ? "b-warn" : "b-mut") + '</td><td class="num">' + (p.expected_return != null ? pct(p.expected_return) : "-") + '</td><td class="num">-</td><td class="num">-</td><td>-</td><td>' + modeBadge(p.prediction_mode) + '</td><td class="tiny">-</td></tr>';
      }
    });
    h += '</tbody></table></div>';
    body.innerHTML = h;
  }

  async function loadEval(body, mode) {
    const q = new URLSearchParams(); if (mode) q.set("mode", mode);
    const r = await pfetch(API + "/evaluation/multi-horizon?" + q.toString()).then(x => x.json());
    const by = r.by_horizon_mode || {}, keys = Object.keys(by);
    if (!keys.length) { body.innerHTML = '<div class="muted tiny">暂无已结算样本，无法评估。先运行预测并「结算已到期」积累真实兑现样本。</div>'; return; }
    function hidNum(k) { const m = String(k).match(/T\+(\d+)/); return m ? parseInt(m[1]) : 999; }
    keys.sort((a, b) => hidNum(a) - hidNum(b) || String(a).localeCompare(String(b)));
    let h = '<div class="muted tiny" style="margin-bottom:6px">按「周期 × 预测模式」分别统计，模式 A/B 严格隔离；「净收益(含成本)」需真实回测引擎，当前未提供 → N/A。</div>';
    h += '<div class="pc-matrix-wrap"><table class="pc-table"><thead><tr><th>周期</th><th>模式</th><th class="num">方向准确率</th><th class="num">MAE</th><th class="num">RMSE</th><th class="num">Brier</th><th class="num">实际平均收益</th><th class="num">净收益(含成本)</th><th class="num">样本数</th></tr></thead><tbody>';
    keys.forEach(k => {
      const g = by[k];
      h += '<tr><td>' + esc(g.horizon) + '</td><td>' + modeBadge(g.prediction_mode) + '</td><td class="num">' + (g.direction_accuracy != null ? (g.direction_accuracy * 100).toFixed(1) + "%" : "-") + ' <span class="muted tiny">(' + (g.direction_samples || 0) + ')</span></td><td class="num">' + fmt2(g.mae) + '</td><td class="num">' + fmt2(g.rmse) + '</td><td class="num">' + (g.brier_direction != null ? Number(g.brier_direction).toFixed(3) : "N/A") + '</td><td class="num ' + signCls(g.avg_actual_return) + '">' + (g.avg_actual_return != null ? pct(g.avg_actual_return) : "-") + '</td><td class="num muted">N/A</td><td class="num">' + (g.n || 0) + '</td></tr>';
    });
    h += '</tbody></table></div>';
    body.innerHTML = h;
  }

  window.pcSettle = async function () {
    $("pcTabStatus").textContent = "结算中…";
    try {
      const r = await pfetch(API + "/settle", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }).then(x => x.json());
      $("pcTabStatus").textContent = "结算完成：settled=" + (r.settled || 0) + "，待结算=" + (r.pending_seen || 0);
      activeTab = "outcomes";
      [].slice.call(document.querySelectorAll(".pc-tab")).forEach(b => b.classList.toggle("active", b.getAttribute("data-tab") === "outcomes"));
      pcLoadTab();
    } catch (e) { $("pcTabStatus").textContent = "结算失败：" + e.message; }
  };
})();
