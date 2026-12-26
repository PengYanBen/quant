// 决策中心（Section 7）：在现有预测中心内整合交易决策面板。全部展示后端结果，前端不算、不改状态。
// 数据源：GET /api/prediction/decision/center?symbol=&capital= （后端基于真实行情/报价/成本计算，ESTIMATE 级）
(function () {
  "use strict";
  const API = "/api/prediction/decision";
  let LAST = null;

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
  function isNum(x) { return x != null && x !== "" && !Number.isNaN(Number(x)); }
  function fm(x, n) { return isNum(x) ? Number(x).toFixed(n == null ? 3 : n) : "-"; }
  function pct(x, n) { return isNum(x) ? (Number(x) * 100).toFixed(n == null ? 2 : n) + "%" : "-"; }
  function money(x) { return isNum(x) ? Number(x).toLocaleString("zh-CN", { maximumFractionDigits: 2 }) : "-"; }
  function signCls(x) { return isNum(x) ? (Number(x) > 0 ? "p-up" : (Number(x) < 0 ? "p-down" : "")) : ""; }
  function badge(t, cls) { return '<span class="pc-badge ' + cls + '">' + esc(t) + '</span>'; }
  function hasEcharts() { return typeof echarts !== "undefined"; }
  async function pfetch(url, opts) {
    opts = opts || {}; opts.credentials = "same-origin";
    let r = await fetch(url, opts);
    if (r.status === 401) {
      const t = window.prompt("该站点已启用访问认证，请输入 API Token：");
      if (t) await fetch("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json" }, credentials: "same-origin", body: JSON.stringify({ token: t }) });
      r = await fetch(url, opts);
    }
    return r;
  }

  window.dcRun = async function () {
    const sym = ($("dcSymbol").value || "").trim();
    if (!/^\d{6}$/.test(sym)) { alert("请输入6位股票代码"); return; }
    const cap = $("dcCapital").value || 30000;
    $("dcRunBtn").disabled = true; $("dcStatus").textContent = "生成中…（真实行情+模型计算）";
    $("dcBody").innerHTML = '<div class="muted tiny">计算中…</div>';
    try {
      const mq = ($("dcMaeQuantile") && $("dcMaeQuantile").value) || "";
      const r = await pfetch(API + "/center?symbol=" + encodeURIComponent(sym) + "&capital=" + encodeURIComponent(cap) + (mq ? ("&mae_quantile=" + encodeURIComponent(mq)) : "")).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "生成失败");
      LAST = r;
      renderAll(r);
      $("dcStatus").textContent = "完成 · " + r.name + "(" + r.symbol + ") · " + (r.quote && r.quote.quote_time ? r.quote.quote_time : "报价时间UNKNOWN");
    } catch (e) {
      $("dcStatus").textContent = "失败：" + e.message;
      $("dcBody").innerHTML = '<div class="p-down tiny">' + esc(e.message) + '</div>';
    } finally { $("dcRunBtn").disabled = false; }
  };

  function renderAll(p) {
    const ev = p.evidence || {};
    $("dcEvidence").innerHTML =
      '<div class="dc-banner">' + badge(ev.grade || "ESTIMATE", "b-warn") +
      ' · 价格类型 <b>' + esc(ev.price_class) + '</b> · 成本 <b>' + esc(ev.cost_status) + '</b> · OOS <b>' + esc(ev.oos_status) + '</b> · 校准 <b>' + esc(ev.calibration_status) + '</b>' +
      '<span class="muted tiny">　' + esc(ev.not_live_ready_reason || "") + '</span></div>';

    let h = "";
    h += renderCredibility(p);
    h += renderOverview(p);
    h += renderModels(p);
    h += renderHorizons(p);
    h += renderComparison(p);
    h += '<div class="dc-charts grid-3">' +
         '<div class="dc-mod"><div class="dc-mod-h">C. 价格走势图（K线+买区+止盈止损+预测终点区间）</div><div id="dcPriceChart" style="height:340px"></div><div class="pc-note">预测区间为<b>终点价格分布</b>（P10–P90），非必然路径；止盈止损为参考价，不保证成交。</div></div>' +
         '<div class="dc-mod"><div class="dc-mod-h">D. 收益风险（Bearish / Base / Bullish）</div><div id="dcScenarioChart" style="height:340px"></div><div id="dcScenarioNote" class="pc-note"></div></div>' +
         '</div>';
    h += renderModelReliability(p);
    h += '<div id="dcTraceModal" class="dc-modal" style="display:none"><div class="dc-modal-inner"><div class="dc-modal-h">计算依据 <a class="dc-x" onclick="dcCloseTrace()">✕</a></div><div id="dcTraceBody"></div></div></div>';
    $("dcBody").innerHTML = h;
    renderPriceChart(p);
    renderScenarioChart(p);
  }

  // ---------- Module A ----------
  function kv(k, v, cls) { return '<div class="dc-kv"><div class="dc-k">' + esc(k) + '</div><div class="dc-v ' + (cls || "") + '">' + v + '</div></div>'; }
  function renderOverview(p) {
    const o = p.overview || {}, q = p.quote || {};
    const _rank = o.estimated_horizon_ranking || []; const recTxt = _rank.length ? _rank.map(function(x){return esc(x.horizon);}).join(" → ") : "无可行周期";
    let h = '<div class="dc-mod"><div class="dc-mod-h">A. 交易决策总览　' + badge(o.decision_status || "?", statusCls(o.decision_status)) + '</div><div class="dc-grid">';
    h += kv("标的", esc(p.name || "") + " (" + esc(p.symbol) + ")");
    h += kv("当前参考价 / 时间", fm(q.current_price) + "　<span class='muted tiny'>" + esc(q.quote_time || "UNKNOWN（非实时，无行情源报价时间）") + "</span>");
    h += kv("估算周期排序(estimated)", '<b>' + recTxt + '</b>');
    h += kv("估算最佳(仅排序，非验证)", o.estimated_best_horizon ? esc(o.estimated_best_horizon) : "-", "muted");
    h += kv("合理买入下限", (o.buy_range_low != null ? fm(o.buy_range_low) : "暂无模型依据（缺入场价值模型）"), "muted");
    h += kv("最高可接受买入价", fm(o.max_acceptable_buy_price), "b-blue");
    h += kv("法定涨跌停区间", fm(o.legal_price_limit_low) + " ~ " + fm(o.legal_price_limit_high) + "　<span class='muted tiny'>（仅交易合法边界，非合理买入依据）</span>", "muted");
    h += kv("优先买入价", o.preferred_entry_price != null ? fm(o.preferred_entry_price) : "—（缺入场价值模型）", "muted");
    h += kv("预计卖出价(首选)", fm(o.expected_sell_price));
    h += kv("止盈参考", (fm(o.take_profit) + " / " + fm(o.take_profit_2)));
    h += kv("止损参考", fm(o.stop_loss), "p-down");
    h += kv("预计净收益率(P50)", pct(o.expected_net_return), signCls(o.expected_net_return));
    h += kv("潜在亏损率", o.potential_loss_rate != null ? pct(o.potential_loss_rate) : "-", "p-down");
    h += '</div><div class="pc-note">' + esc(o.note || "") + '　<a class="dc-link" onclick="dcShowTrace(null)">查看总计算依据 ›</a></div></div>';
    if ((o.decision_status || "") === "NO_VALID_MODEL_DECISION") {
      var _px = (q.current_price != null) ? Number(q.current_price) : null;
      var _lotCost = (_px != null) ? _px * 100 : null;
      var _cap = (o.capital != null) ? Number(o.capital) : null;
      var _msg = '<div class="dc-banner" style="background:rgba(239,68,68,.08);border-color:rgba(239,68,68,.4);margin-top:8px">'
        + '<b>本次无可执行交易计划（NO_VALID_MODEL_DECISION）。</b>统计基线已产出各周期名义价格分布（P10–P90，见下方 B 区各周期），但未生成买卖计划。';
      if (_lotCost != null && _cap != null) {
        _msg += '该股一手(100股)约需 <b>¥' + money(_lotCost) + '</b>，当前资金 <b>¥' + money(_cap) + '</b>'
          + (_cap < _lotCost ? '，<b>不足以买入一手</b> → 请在顶部下拉中选择 ≥ ¥' + money(_lotCost) + ' 的资金档位，或改选低价标的。' : '。');
      }
      var _bl = (p.evidence && p.evidence.block_reasons) || [];
      if (_bl.length) _msg += '<br><span class="tiny muted">证据/阻断：' + esc(_bl.join('；')) + '</span>';
      _msg += '</div>';
      h += _msg;
    }
    return h;
  }
  function statusCls(s) { if (!s) return "b-mut"; if (s === "READY") return "b-ok"; if (s === "ESTIMATE_ONLY" || s === "NA") return "b-warn"; return "b-err"; }

  // ---------- Module 0: 可信等级（verification_grade + detail） ----------
  var GRADE_CN = {
    VERIFIED_OOS: "已验证前向 OOS（真实合格样本≥阈值且校准验证通过）",
    WALK_FORWARD: "仅研究级 Walk-forward 回测证据（非正式前向 OOS）",
    UNCALIBRATED_NOMINAL: "未校准名义估算（有有效分布，但无真实 OOS/校准）",
    CANNOT_VERIFY: "无可验证证据（含缺失/fixture/无效分布）"
  };
  var GRADE_CLS = { VERIFIED_OOS: "b-ok", WALK_FORWARD: "b-warn", UNCALIBRATED_NOMINAL: "b-warn", CANNOT_VERIFY: "b-err" };
  function renderCredibility(p) {
    var g = p.verification_grade || "CANNOT_VERIFY";
    var d = p.verification_grade_detail || {};
    var usable = (g === "VERIFIED_OOS");
    var reasons = (d.reasons || []).map(esc).join("；") || "-";
    var adopted = d.adopted_model ? ((d.adopted_model.model_name || "") + " " + (d.adopted_model.model_version || "")) : "无采纳模型（统计基线 / 无有效模型）";
    var h = '<div class="dc-mod"><div class="dc-mod-h">0. 当前预测可信等级　' + badge(g, GRADE_CLS[g] || "b-mut") + '</div>';
    h += '<div class="dc-banner"><b>等级：' + badge(g, GRADE_CLS[g] || "b-mut") + '</b>　' + esc(GRADE_CN[g] || g) +
         '<br>降级原因：<span class="tiny">' + esc(reasons) + '</span>' +
         '<br>对应模型：<b>' + esc(adopted) + '</b>　对应周期：<b>' + esc(d.horizon || "-") + '</b>' +
         '<br>是否可作为历史验证结论：<b class="' + (usable ? "p-up" : "p-down") + '">' + (usable ? "是（已验证前向 OOS）" : "否（不得当作已通过历史验证的收益结论）") + '</b></div>';
    h += '<div class="pc-note">四状态：VERIFIED_OOS=已验证前向OOS；WALK_FORWARD=仅研究回测；UNCALIBRATED_NOMINAL=未校准名义估算；CANNOT_VERIFY=不可验证。当前无真实前向 OOS 样本时绝不显示 VERIFIED_OOS。' + esc(d.note || "") + '</div></div>';
    return h;
  }

  // ---------- Module B-3: 模型×周期对比（消费后端 model_horizon_comparison） ----------
  function renderComparison(p) {
    var rows = p.model_horizon_comparison || [];
    if (!rows.length) return "";
    function perfTxt(ap) {
      if (!ap) return '<span class="muted tiny">暂无真实 OOS 表现</span>';
      return 'MAE ' + pct(ap.mae) + ' / MFE ' + pct(ap.mfe) + ' <span class="muted tiny">(样本' + esc(ap.sample_count) + ')</span>';
    }
    function gBadge(g) { return badge(g || "CANNOT_VERIFY", GRADE_CLS[g] || "b-mut"); }
    var h = '<div class="dc-mod"><div class="dc-mod-h">B·模型×周期对比（后端 model_horizon_comparison 直出；无事件→NO_PREDICTION；无 OOS→暂无真实 OOS 表现；不平均冒充 Ensemble）</div><div class="pc-matrix-wrap"><table class="pc-table"><thead><tr>' +
      '<th>模型</th><th>版本</th><th>周期</th><th>状态</th><th class="num">P10</th><th class="num">P50</th><th class="num">P90</th><th class="num">最高买</th><th class="num">目标卖</th><th class="num">净收益</th><th class="num">净RR</th><th>实际历史(MAE/MFE)</th><th>可信等级</th></tr></thead><tbody>';
    rows.forEach(function (r) {
      var noPred = (r.status === "NO_PREDICTION");
      var stBadge = badge(r.status || "-", noPred ? "b-mut" : (r.status === "OK" ? "b-ok" : "b-warn"));
      h += '<tr' + (noPred ? ' class="muted"' : '') + '><td>' + esc(r.model_name) + '</td><td class="tiny">' + esc(r.model_version || "-") + '</td><td>' + esc(r.horizon) + '</td><td>' + stBadge + '</td>' +
        '<td class="num">' + fm(r.p10) + '</td><td class="num">' + fm(r.p50) + '</td><td class="num">' + fm(r.p90) + '</td>' +
        '<td class="num">' + fm(r.max_acceptable_buy_price) + '</td><td class="num">' + fm(r.expected_sell_price) + '</td>' +
        '<td class="num ' + signCls(r.net_return) + '">' + pct(r.net_return) + '</td><td class="num">' + fm(r.net_rr, 2) + '</td>' +
        '<td class="tiny">' + perfTxt(r.actual_performance) + '</td><td>' + gBadge(r.verification_grade) + '</td></tr>';
    });
    h += '</tbody></table></div><div class="pc-note">各模型×周期独立；NO_PREDICTION=无真实预测事件；「暂无真实 OOS 表现」=无合格前向 OOS 样本（绝不伪造）。不同模型预测不平均、不冒充 Ensemble。</div></div>';
    return h;
  }

  // ---------- Module B ----------
  function renderHorizons(p) {
    const hz = p.horizons || {};
    let h = '<div class="dc-mod"><div class="dc-mod-h">B. 不同周期交易计划（T+1 / T+3 / T+5）</div><div class="dc-hz-wrap">';
    ["T+1", "T+3", "T+5"].forEach(function (k) {
      const v = hz[k]; if (!v) return;
      const b = v.buy || {}, s = v.sell || {}, cq = (v.quantiles || {}).close || {}, r = v.risk || {};
      h += '<div class="dc-hz-card">';
      h += '<div class="dc-hz-title">' + esc(k) + ' <span class="muted tiny">目标日 ' + esc(v.target_date || "-") + '</span> ' + badge(v.status || "?", statusCls(v.status)) + '</div>';
      h += '<table class="pc-table">';
      h += row2("预测终点(close)", "P10 " + fm(cq.p10) + " · P25 " + fm(cq.p25) + " · P50 " + fm(cq.p50) + " · P75 " + fm(cq.p75) + " · P90 " + fm(cq.p90));
      h += row2("合理买入下限 / 最高可接受", (b.reasonable_buy_low != null ? fm(b.reasonable_buy_low) : "暂无模型依据") + " / " + fm(b.max_acceptable_buy_price) + "（建议 " + (b.order_shares != null ? b.order_shares : "-") + " 股）");
      h += row2("法定涨跌停区间", fm(b.legal_price_limit_low) + " ~ " + fm(b.legal_price_limit_high) + "　<span class='muted tiny'>（非买入价值判断）</span>");
      if (s && s.preferred_sell_price != null) {
        h += row2("卖出计划", "首选 " + fm(s.preferred_sell_price) + " · 止盈 " + fm(s.take_profit_1) + "/" + fm(s.take_profit_2) + " · 止损 " + fm(s.stop_loss_price) + " · 时间退出 " + esc(s.time_exit_date || "-"));
      }
      h += row2("净收益(P50) / 净RR", '<span class="' + signCls(b.net_return) + '">' + pct(b.net_return) + '</span> / ' + fm(b.net_rr, 2));
      var _mq = r.mae_is_risk_quantile ? (' ·风险分位' + String(r.mae_quantile_used || "").toUpperCase() + ' 样本' + esc(r.mae_sample_count) + ' 版本' + esc(r.mae_calculation_version || "-")) : ' ·均值MAE(未选分位)';
      h += row2("最大风险 MAE / MFE", pct(-Math.abs(r.mae || 0)) + " / " + pct(r.mfe || 0) + ' <span class="muted tiny">(' + esc(r.mae_source || "historical") + _mq + ')</span>');
      if (v.capital_pnls && v.capital_pnls.length) {
        h += row2("指定资金净收益", v.capital_pnls.map(function (c) { return money(c.capital) + "→" + fm(c.net, 0) + "元(" + pct(c.net_return) + ")"; }).join("　"));
      }
      if (!b.feasible) h += row2("状态", '<span class="p-down">' + esc(b.reason || "不可行") + "</span>");
      h += '</table>';
      h += '<div class="pc-note">证据：' + badge(v.status || "?", statusCls(v.status)) + '　<a class="dc-link" onclick="dcShowTrace(\'' + esc(k) + '\')">计算依据 ›</a></div>';
      h += '</div>';
    });
    h += '</div></div>';
    return h;
  }
  function row2(k, v) { return '<tr><td class="muted tiny" style="white-space:nowrap">' + esc(k) + '</td><td>' + v + '</td></tr>'; }

  // ---------- Module B-2: 多模型预测对比 ----------
  function renderModels(p) {
    const models = p.models || [];
    if (!models.length) return "";
    function cellP50(m, hz) { const v = (m.horizons || {})[hz] || {}; const cq = (v.quantiles || {}).close || {}; return cq.p50 != null ? fm(cq.p50) : "—"; }
    function cellNR(m, hz) { const v = (m.horizons || {})[hz] || {}; const b = v.buy || {}; return b.net_return != null ? ('<span class="' + signCls(b.net_return) + '">' + pct(b.net_return) + '</span>') : "—"; }
    let h = '<div class="dc-mod"><div class="dc-mod-h">B·多模型预测对比（各模型独立，不混算/不平均冒充 Ensemble；无事件→NO_PREDICTION）</div><div class="pc-matrix-wrap"><table class="pc-table"><thead><tr><th>模型</th><th>版本</th><th>来源</th><th>状态</th><th class="num">T+1 P50</th><th class="num">T+3 P50</th><th class="num">T+5 P50</th><th class="num">T+1净收益</th><th>OOS</th></tr></thead><tbody>';
    models.forEach(function (m) {
      const oos = m.oos || {};
      h += '<tr><td>' + esc(m.model_name) + '</td><td>' + esc(m.model_version || "-") + '</td><td class="tiny">' + esc(m.source) + '</td><td>' +
        badge(m.status, m.status === "OK" ? "b-ok" : ((m.status === "NO_PREDICTION" || m.status === "NO_PRODUCTION_ARTIFACT") ? "b-mut" : "b-warn")) + '</td>' +
        '<td class="num">' + cellP50(m, "T+1") + '</td><td class="num">' + cellP50(m, "T+3") + '</td><td class="num">' + cellP50(m, "T+5") + '</td>' +
        '<td class="num">' + cellNR(m, "T+1") + '</td><td class="tiny">' + esc(oos.status || "-") + '</td></tr>';
    });
    h += '</tbody></table></div><div class="pc-note">各模型独立查询自身 OOS/校准，绝不混算或把不同模型 P10/P50/P90 平均冒充融合；无真实预测事件的模型显示 NO_PREDICTION。</div></div>';
    return h;
  }

  // ---------- Module C: price chart ----------
  function renderPriceChart(p) {
    const el = $("dcPriceChart"); if (!el || !hasEcharts()) { if (el) el.innerHTML = '<div class="muted tiny">图表库未加载</div>'; return; }
    const c = p.chart || {}, hist = (c.history || []);
    const downsample = hist.slice(-90);
    const dates = downsample.map(x => x.date);
    const closes = downsample.map(x => +(+x.close).toFixed(3));
    const o = p.overview || {}, rec = (p.horizons || {})[o.estimated_best_horizon] || {};
    const hs = ["T+1", "T+3", "T+5"];
    const targetLabels = hs.map(h => ((c.horizons || {})[h] || {}).target_date || h);
    const cats = dates.concat(targetLabels);
    const base = dates.length;
    const histSeries = closes.concat([null, null, null]);
    const p10 = [], p50 = [], p90 = [];
    for (let i = 0; i < base; i++) { p10.push(null); p50.push(null); p90.push(null); }
    hs.forEach(function (h) { const cc = ((c.horizons || {})[h] || {}).close || {}; p10.push(cc.p10 != null ? cc.p10 : null); p50.push(cc.p50 != null ? cc.p50 : null); p90.push(cc.p90 != null ? cc.p90 : null); });
    const rb = rec.buy || {}, rs = rec.sell || {};
    const markLines = [{ yAxis: o.current_price != null ? o.current_price : c.current_price, name: "现价", lineStyle: { color: "#eab308", type: "solid" }, label: { formatter: "现价 " + fm(c.current_price), color: "#eab308" } }];
    if (rb.max_acceptable_buy_price != null) markLines.push({ yAxis: rb.max_acceptable_buy_price, name: "买入上限", lineStyle: { color: "#3b82f6", type: "dashed" }, label: { formatter: "买≤" + fm(rb.max_acceptable_buy_price), color: "#3b82f6" } });
    if (rs.take_profit_1 != null) markLines.push({ yAxis: rs.take_profit_1, name: "止盈", lineStyle: { color: "#22c55e", type: "dashed" }, label: { formatter: "止盈 " + fm(rs.take_profit_1), color: "#22c55e" } });
    if (rs.stop_loss_price != null) markLines.push({ yAxis: rs.stop_loss_price, name: "止损", lineStyle: { color: "#ef4444", type: "dashed" }, label: { formatter: "止损 " + fm(rs.stop_loss_price), color: "#ef4444" } });
    if (rs.preferred_sell_price != null) markLines.push({ yAxis: rs.preferred_sell_price, name: "目标卖", lineStyle: { color: "#38bdf8", type: "dotted" }, label: { formatter: "目标卖 " + fm(rs.preferred_sell_price), color: "#38bdf8" } });
    if (!el._c) el._c = echarts.init(el, "dark");
    el._c.setOption({
      backgroundColor: "transparent",
      title: { text: "价格走势 + 预测终点区间（估算最佳" + (o.estimated_best_horizon || "-") + "）", left: "center", textStyle: { color: "#c9d1d9", fontSize: 12, fontWeight: "normal" } },
      tooltip: { trigger: "axis" },
      legend: { data: ["历史收盘", "P90", "P50", "P10"], top: 22, textStyle: { color: "#8b97a8" } },
      grid: { left: 56, right: 16, top: 52, bottom: 40 },
      xAxis: { type: "category", data: cats, axisLabel: { color: "#8b97a8", interval: Math.max(0, Math.floor(cats.length / 8)) } },
      yAxis: { type: "value", scale: true, axisLabel: { color: "#8b97a8" }, splitLine: { lineStyle: { color: "rgba(148,163,184,.12)" } } },
      series: [
        { name: "历史收盘", type: "line", data: histSeries, showSymbol: false, lineStyle: { width: 1.5, color: "#93c5fd" }, markLine: { symbol: "none", data: markLines } },
        { name: "P90", type: "line", data: p90, symbol: "circle", symbolSize: 6, lineStyle: { type: "dashed", color: "#22c55e" } },
        { name: "P50", type: "line", data: p50, symbol: "circle", symbolSize: 7, lineStyle: { color: "#eab308" } },
        { name: "P10", type: "line", data: p10, symbol: "circle", symbolSize: 6, lineStyle: { type: "dashed", color: "#ef4444" } }
      ]
    }, true);
    try { el._c.resize(); } catch (e) {}
  }

  // ---------- Module D: scenario chart ----------
  function renderScenarioChart(p) {
    const o = p.overview || {}, rec = (p.horizons || {})[o.estimated_best_horizon];
    const el = $("dcScenarioChart"), note = $("dcScenarioNote");
    if (!rec || !rec.sell || !rec.sell.net_profit_breakdown) {
      if (el) el.innerHTML = '<div class="muted tiny">推荐周期无可行卖出计划（证据/约束不足），无可视化收益场景。</div>';
      if (note) note.textContent = "说明：无可行买入/卖出计划时不展示收益场景（不硬凑数字）。";
      return;
    }
    const bd = rec.sell.net_profit_breakdown, sc = rec.sell.scenario_pnl || {};
    const cats = ["Bearish(P10)", "Base(P50)", "Bullish(P90)"], keys = ["p10", "p50", "p90"];
    const gross = keys.map(k => (bd[k] || {}).gross_profit), net = keys.map(k => (bd[k] || {}).net_profit), nr = keys.map(k => (bd[k] || {}).net_return);
    const cost = (bd.p50 || {}).total_cost, maxLoss = rec.buy ? rec.buy.loss_amt : null;
    if (note) note.innerHTML = "成本合计(P50) <b>" + money(cost) + "</b> 元（佣金/印花税/过户费/滑点）· 止损最大亏损 <b class='p-down'>" + (isNum(maxLoss) ? money(Math.abs(maxLoss)) : "-") + "</b> 元 · 净收益=毛收益−成本";
    if (!hasEcharts() || !el) { if (el) el.innerHTML = '<div class="muted tiny">图表库未加载</div>'; return; }
    if (!el._c) el._c = echarts.init(el, "dark");
    el._c.setOption({
      backgroundColor: "transparent",
      title: { text: "收益场景：毛/净利润(元) + 净收益率(%)", left: "center", textStyle: { color: "#c9d1d9", fontSize: 12, fontWeight: "normal" } },
      tooltip: { trigger: "axis" }, legend: { data: ["毛收益", "净收益", "净收益率"], top: 22, textStyle: { color: "#8b97a8" } },
      grid: { left: 62, right: 50, top: 52, bottom: 40 },
      xAxis: { type: "category", data: cats, axisLabel: { color: "#8b97a8" } },
      yAxis: [
        { type: "value", name: "元", axisLabel: { color: "#8b97a8" }, splitLine: { lineStyle: { color: "rgba(148,163,184,.12)" } } },
        { type: "value", name: "%", axisLabel: { color: "#8b97a8", formatter: "{value}%" }, splitLine: { show: false } }
      ],
      series: [
        { name: "毛收益", type: "bar", data: gross, itemStyle: { color: "rgba(148,163,184,.5)" } },
        { name: "净收益", type: "bar", data: net.map(v => ({ value: v, itemStyle: { color: v == null ? "#475569" : (v >= 0 ? "#22c55e" : "#ef4444") } })) },
        { name: "净收益率", type: "line", yAxisIndex: 1, data: nr.map(v => v == null ? null : +(v * 100).toFixed(2)), itemStyle: { color: "#eab308" }, symbol: "circle", symbolSize: 7 }
      ]
    }, true);
    try { el._c.resize(); } catch (e) {}
  }

  // ---------- Module E: model reliability ----------
  function renderModelReliability(p) {
    const mr = p.model_reliability || {}, o = p.overview || {}, rec = (p.horizons || {})[o.estimated_best_horizon] || {}, r = rec.risk || {};
    let h = '<div class="dc-mod"><div class="dc-mod-h">E. 模型可靠性（OOS 独立聚合，不混版本/周期）　' + badge(mr.status || "?", mr.status === "OK" ? "b-ok" : "b-warn") + '</div>';
    h += '<div class="pc-matrix-wrap"><table class="pc-table"><thead><tr><th>模型</th><th>版本</th><th class="num">MAE</th><th class="num">Pinball</th><th class="num">80%覆盖</th><th class="num">区间宽度</th><th class="num">OOS样本</th><th>状态</th></tr></thead><tbody>';
    const models = mr.models || [];
    if (models.length) {
      models.forEach(function (m) {
        const mt = m.metrics || {};
        h += '<tr><td>' + esc(m.model_name) + '</td><td>' + esc(m.model_version) + '</td><td class="num">' + fm(mt.path_mae) + '</td><td class="num">' + (mt.pinball_loss ? fm((mt.pinball_loss.close || {}).p50) : "-") + '</td><td class="num">' + (mt.coverage_80 != null ? pct(mt.coverage_80) : "-") + '</td><td class="num">' + fm(mt.interval_width_80) + '</td><td class="num">' + (m.sample_count || 0) + '</td><td>' + badge(m.status, m.status === "OK" ? "b-ok" : "b-warn") + '</td></tr>';
      });
    } else {
      // 显示当前所用模型（真实历史路径 MAE/MFE），并如实标注 OOS/校准缺失
      h += '<tr><td>statistical_mc</td><td>real_empirical_v1</td><td class="num">' + pct(-Math.abs(r.mae || 0)) + ' *</td><td class="num">-</td><td class="num">-</td><td class="num">-</td><td class="num">0</td><td>' + badge("OOS BLOCKED", "b-warn") + '</td></tr>';
      h += '<tr><td colspan="8" class="tiny muted">' + esc(mr.note || "无合格真实 OOS 样本，无法给出可验证的 MAE/MFE/Pinball/覆盖率。* 为该模型真实历史路径统计，非 OOS 评估。校准状态 nominal_uncalibrated。") + '</td></tr>';
    }
    h += '</tbody></table></div></div>';
    return h;
  }

  // ---------- Module F: calc trace ----------
  window.dcShowTrace = function (hz) {
    const p = LAST; if (!p) return;
    const ct = p.calc_trace || {};
    let body = '<div class="dc-trace">';
    body += '<h4>原始输入</h4><pre>' + esc(JSON.stringify(ct.input, null, 2)) + '</pre>';
    body += '<h4>模型 / 方法</h4><pre>' + esc(JSON.stringify(ct.model, null, 2)) + '</pre>';
    body += '<h4>交易成本（实际参与计算）</h4><pre>' + esc(JSON.stringify(ct.cost, null, 2)) + '</pre>';
    body += '<h4>公式</h4><pre>' + esc(JSON.stringify(ct.formula, null, 2)) + '</pre>';
    if (hz && (p.horizons || {})[hz]) {
      const v = p.horizons[hz];
      body += '<h4>' + esc(hz) + ' 该周期决策明细</h4><pre>' + esc(JSON.stringify({ status: v.status, quantiles: v.quantiles, risk: v.risk, buy: v.buy, sell: v.sell }, null, 2)) + '</pre>';
    }
    body += '<h4>阻断原因 / 证据等级</h4><pre>' + esc(JSON.stringify({ grade: (p.evidence || {}).grade, block_reasons: (p.evidence || {}).block_reasons, detail: ct.block_reason_detail }, null, 2)) + '</pre>';
    body += '</div>';
    $("dcTraceBody").innerHTML = body;
    $("dcTraceModal").style.display = "flex";
  };
  window.dcCloseTrace = function () { const m = $("dcTraceModal"); if (m) m.style.display = "none"; };

  window.addEventListener("resize", function () {
    ["dcPriceChart", "dcScenarioChart"].forEach(function (id) { const el = $(id); if (el && el._c) { try { el._c.resize(); } catch (e) {} } });
  });
})();
