// Stage2 · T+1 次日价格预测前端（独立，不重写全站；含 ECharts 图表化）
(function () {
  const API = "/api/prediction";
  let selected = [];

  // R5-P1-02：认证感知 fetch —— 401 时提示输入令牌换取会话 Cookie，然后重试一次
  async function _plogin() {
    const t = window.prompt("该站点已启用访问认证，请输入访问令牌(API Token)：");
    if (!t) throw new Error("未提供访问令牌");
    const r = await fetch("/api/auth/login", {
      method: "POST", headers: { "Content-Type": "application/json" },
      credentials: "same-origin", body: JSON.stringify({ token: t }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok || !j.ok) throw new Error(j.error || "登录失败");
  }
  async function pfetch(url, opts) {
    opts = opts || {}; opts.credentials = "same-origin";
    let r = await fetch(url, opts);
    if (r.status === 401) { await _plogin(); r = await fetch(url, opts); }
    return r;
  }

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
  function pct(x) { return (x == null) ? "-" : (x * 100).toFixed(1) + "%"; }
  function num(x) { return (x == null) ? "-" : Number(x).toLocaleString("zh-CN"); }
  function mclose(m) { return (m && m.targets && m.targets.close) ? m.targets.close.p50 : null; }
  function hasEcharts() { return typeof echarts !== "undefined"; }

  window.predAddCodes = function () {
    const raw = ($("predCode").value || "").trim();
    if (!raw) return;
    raw.split(/[,，\s]+/).forEach(c => { c = c.trim(); if (c && selected.indexOf(c) < 0) selected.push(c); });
    $("predCode").value = "";
    renderSelected();
  };

  function renderSelected() {
    const box = $("predSelected");
    if (!selected.length) { box.innerHTML = '<span class="muted tiny">未选择股票</span>'; return; }
    box.innerHTML = selected.map(c =>
      `<span class="chip" style="margin:3px">${esc(c)} <a href="#" onclick="window.predRemove('${esc(c)}');return false;" style="color:#ef4444">✕</a></span>`
    ).join("");
  }

  window.predRemove = function (c) { selected = selected.filter(x => x !== c); renderSelected(); };

  async function pollTask(tid, statusEl) {
    const t0 = Date.now();
    while (Date.now() - t0 < 240000) {
      const r = await pfetch(`${API}/task/${tid}`).then(x => x.json());
      if (r.status === "done") return r.result;
      if (r.status === "error") throw new Error(r.error || "任务失败");
      if (r.status === "interrupted" || r.status === "cancelled" || r.status === "rejected")
        throw new Error("任务已终止(" + r.status + ")，请重新提交");
      if (statusEl) statusEl.textContent = "运行中…(" + r.status + ")";
      await new Promise(res => setTimeout(res, 1200));
    }
    throw new Error("任务超时");
  }

  // ---------------- 图表：预测区间 ----------------
  function renderPredChart(rows) {
    const el = $("predChart"); if (!el) return;
    if (!hasEcharts()) { el.innerHTML = '<div class="muted tiny">图表库未加载</div>'; return; }
    const ok = rows.filter(p => !p.error);
    if (!ok.length) { if (window._predChart) window._predChart.clear(); return; }
    const cats = ok.map(p => p.code);
    const cur = ok.map(p => p.current_close);
    const lo = ok.map(p => (p.targets.low || {}).p50);
    const cl = ok.map(p => (p.targets.close || {}).p50);
    const hi = ok.map(p => (p.targets.high || {}).p50);
    if (!window._predChart) window._predChart = echarts.init(el, "dark");
    window._predChart.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      legend: { data: ["今收", "预测最低P50", "预测收盘P50", "预测最高P50"], textStyle: { color: "#8b97a8" } },
      grid: { left: 52, right: 20, top: 44, bottom: 30 },
      xAxis: { type: "category", data: cats, axisLabel: { color: "#8b97a8" } },
      yAxis: { type: "value", scale: true, axisLabel: { color: "#8b97a8" }, splitLine: { lineStyle: { color: "#1c2333" } } },
      series: [
        { name: "今收", type: "bar", data: cur, itemStyle: { color: "#8b97a8" } },
        { name: "预测最低P50", type: "bar", data: lo, itemStyle: { color: "#22c55e" } },
        { name: "预测收盘P50", type: "bar", data: cl, itemStyle: { color: "#eab308" } },
        { name: "预测最高P50", type: "bar", data: hi, itemStyle: { color: "#ef4444" } }
      ]
    }, true);
    window._predChart.resize();
  }

  // ---------------- 预测 ----------------
  window.predRun = async function () {
    if (!selected.length) { alert("请先添加股票代码"); return; }
    $("predStatus").textContent = "提交任务…";
    $("predResults").innerHTML = '<div class="loading"><span class="spinner"></span>预测计算中…</div>';
    try {
      const r = await pfetch(`${API}/run`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ codes: selected }),
      }).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "提交失败");
      const result = await pollTask(r.task_id, $("predStatus"));
      $("predStatus").textContent = "完成";
      renderResults(result);
    } catch (e) {
      $("predStatus").textContent = "失败：" + e.message;
      $("predResults").innerHTML = '<div class="err">' + esc(e.message) + "</div>";
    }
  };

  function intervalLabel(it) {
    if (it === "conformal_calibrated") return "共形校准";
    if (it === "nominal_uncalibrated") return "名义(未校准)";
    return "名义";
  }
  function renderResults(result) {
    const rows = (result && result.results) || [];
    if (!rows.length) { $("predResults").innerHTML = '<div class="muted">无结果</div>'; return; }
    let h = '<div class="table-wrap"><table><thead><tr><th>代码</th><th>名称</th><th>数据截止</th><th>今收</th>' +
      '<th>名义收盘(P10/P50/P90)</th><th>校准后收盘(P10/P50/P90)</th><th>最高(P50)</th><th>最低(P50)</th><th>区间类型</th><th>涨/跌/横</th><th>主模型</th><th>状态</th></tr></thead><tbody>';
    rows.forEach(p => {
      const t = p.targets || {};
      const c = t.close || {}, hi = t.high || {}, lo = t.low || {}, pr = p.probabilities || {};
      const st = p.error ? `<span class="down">${esc(p.error)}</span>` : `<span class="up">OK</span>`;
      const pm = p.error ? '-' : esc(p.primary_model || 'statistical_baseline');
      const ct = (p.calibrated_targets || {}).close || {};
      const it = p.interval_type || 'nominal_p10_p90';
      let calTxt;
      if (it === 'conformal_calibrated' && ct.p10 != null) {
        calTxt = `${num(ct.p10)} / <b>${num(ct.p50)}</b> / ${num(ct.p90)}`;
      } else if (p.calibration_rejected_reason) {
        calTxt = `<span class="down tiny">校准被拒：${esc(p.calibration_rejected_reason)}</span>`;
      } else {
        calTxt = '<span class="muted tiny">未校准</span>';
      }
      h += `<tr><td>${esc(p.code)}</td><td>${esc(p.name)}</td><td>${esc(p.asof)}</td><td>${num(p.current_close)}</td>` +
        `<td>${num(c.p10)} / <b>${num(c.p50)}</b> / ${num(c.p90)}</td>` +
        `<td>${calTxt}</td>` +
        `<td>${num(hi.p50)}</td><td>${num(lo.p50)}</td>` +
        `<td>${esc(intervalLabel(it))}</td>` +
        `<td>${pct(pr.up)} / ${pct(pr.down)} / ${pct(pr.flat)}</td><td>${pm}</td><td>${st}</td></tr>`;
    });
    h += "</tbody></table></div>";

    h += '<h4 style="margin-top:12px">模型竞技场（收盘 P50 / ARIMA 次日收盘 / 波动 / HMM 状态）</h4>';
    h += '<div class="table-wrap"><table><thead><tr><th>代码</th><th>统计基准</th><th>LightGBM</th><th>XGBoost</th><th>融合</th><th>ARIMA</th><th>GARCH波动%</th><th>HMM</th></tr></thead><tbody>';
    rows.forEach(p => {
      if (p.error) { return; }
      const mo = p.models || {};
      const ens = p.ensemble_targets && p.ensemble_targets.close ? p.ensemble_targets.close.p50 : mclose(mo.ensemble);
      const arima = (mo.arima && mo.arima.available) ? mo.arima.next_close : null;
      const garch = (mo.garch && mo.garch.available) ? mo.garch.cond_vol_pct : null;
      const hmm = (mo.hmm && mo.hmm.available) ? ('S' + mo.hmm.latest_state + '(隐状态)') : null;
      h += `<tr><td>${esc(p.code)}</td><td>${num(mclose(mo.statistical_mc))}</td>` +
        `<td>${num(mclose(mo.lightgbm))}</td><td>${num(mclose(mo.xgboost))}</td>` +
        `<td><b>${num(ens)}</b></td><td>${num(arima)}</td><td>${garch == null ? '-' : num(garch)}</td><td>${esc(hmm || '-')}</td></tr>`;
    });
    h += "</tbody></table></div>";
    h += '<div class="muted tiny" style="margin-top:8px">当前主结果 = 统计基准（Monte Carlo 经验分布）；ML/融合未证明更优，仅作并列候选。区间类型逐票见上表：<b>共形校准</b> 表示已用历史残差校准（详见接口 calibration_applied）；<b>名义(未校准)</b> 表示无可用校准或校准被拒（原因见上表）。所有区间均已做 LOW≤CLOSE≤HIGH 与涨跌停修正。融合是否更优见下方「对比回测」。</div>';
    $("predResults").innerHTML = h;
    renderPredChart(rows);
  }

  // ---------------- 图表：回测对比（各模型各目标 MAE） ----------------
  function renderCmpChart(metrics) {
    const el = $("cmpChart"); if (!el) return;
    if (!hasEcharts()) { el.innerHTML = '<div class="muted tiny">图表库未加载</div>'; return; }
    const models = ["statistical_mc", "atr_baseline", "naive", "lightgbm", "xgboost", "ensemble"];
    const present = models.filter(m => metrics[m] && metrics[m].close);
    if (!present.length) { if (window._cmpChart) window._cmpChart.clear(); return; }
    const getMae = (m, t) => { try { return metrics[m][t].mae; } catch (e) { return null; } };
    if (!window._cmpChart) window._cmpChart = echarts.init(el, "dark");
    window._cmpChart.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      legend: { data: ["close MAE", "high MAE", "low MAE"], textStyle: { color: "#8b97a8" } },
      grid: { left: 56, right: 20, top: 44, bottom: 54 },
      xAxis: { type: "category", data: present, axisLabel: { color: "#8b97a8", rotate: 20 } },
      yAxis: { type: "value", name: "MAE", scale: true, axisLabel: { color: "#8b97a8" }, splitLine: { lineStyle: { color: "#1c2333" } } },
      series: [
        { name: "close MAE", type: "bar", data: present.map(m => getMae(m, "close")), itemStyle: { color: "#eab308" } },
        { name: "high MAE", type: "bar", data: present.map(m => getMae(m, "high")), itemStyle: { color: "#ef4444" } },
        { name: "low MAE", type: "bar", data: present.map(m => getMae(m, "low")), itemStyle: { color: "#22c55e" } }
      ]
    }, true);
    window._cmpChart.resize();
  }

  // ---------------- 对比回测 ----------------
  window.predCompare = async function () {
    const code = ($("cmpCode").value || "").trim();
    if (!code) { alert("请输入要对比回测的代码"); return; }
    const days = parseInt($("cmpDays").value || "30", 10);
    $("cmpStatus").textContent = "提交任务…(训练ML较慢，请耐心)";
    $("cmpResults").innerHTML = '<div class="loading"><span class="spinner"></span>样本外多模型回测中…</div>';
    if (window._cmpChart) window._cmpChart.clear();
    try {
      const r = await pfetch(`${API}/backtest/run`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ codes: [code], mode: "compare", days: days }),
      }).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "提交失败");
      const result = await pollTask(r.task_id, $("cmpStatus"));
      const _q = (result && result.result_quality) ||
        (result && result.metrics && result.metrics._window && result.metrics._window.result_quality) || "complete";
      $("cmpStatus").textContent = _q === "complete" ? "完成" : ("完成（结果 " + _q + "）");
      renderCompare(result.metrics || {}, _q);
    } catch (e) {
      $("cmpStatus").textContent = "失败：" + e.message;
      $("cmpResults").innerHTML = '<div class="err">' + esc(e.message) + "</div>";
    }
  };

  function renderCompare(metrics, resultQuality) {
    if (metrics.error) { $("cmpResults").innerHTML = '<div class="err">' + esc(metrics.error) + "</div>"; return; }
    const v = metrics._verdict || {};
    const w = metrics._window || {};
    const quality = resultQuality || w.result_quality || "complete";
    let banner = "";
    if (quality !== "complete" || w.rule_status_incomplete) {
      const unkDays = num(w.rule_status_uncertain_days);
      const planned = num(w.planned_days);
      const flds = (w.rule_status_unknown_fields && w.rule_status_unknown_fields.length)
        ? w.rule_status_unknown_fields.join("、") : "ST/IPO/退市整理";
      const note = esc(w.rule_status_note || "");
      const color = quality === "incomplete" ? "#ef4444" : "#fbbf24";
      banner = '<div style="border:1px solid ' + color + ';background:#2a2412;color:' + color +
        ';padding:8px 12px;border-radius:8px;margin-bottom:8px">' +
        '<b>⚠ 结果质量：' + esc(quality) + '（规则近似回测）</b> — 未知状态 ' + unkDays + '/' + planned +
        ' 日；未知字段：' + esc(flds) + '。' +
        '<div class="tiny" style="margin-top:4px;color:#d1d5db">' + note +
        '。该结果仅按板块规则近似，不可作为完整交易制度验证。</div></div>';
    }
    let h = banner + '<div class="table-wrap"><table><thead><tr><th>目标</th><th>参照独立基准</th><th>共同有效日</th><th>融合 vs 参照</th><th>各模型 MAE(共同日)</th><th>描述性最佳</th></tr></thead><tbody>';
    ["high", "low", "close"].forEach(t => {
      const vv = v[t]; if (!vv) return;
      const ref = vv.reference_independent || w.reference_model || "-";
      const fb = vv.fusion_better === true ? '<span class="up">融合更优</span>'
        : (vv.fusion_better === false ? '<span class="down">未更优(保留独立)</span>' : '<span class="muted">未定</span>');
      const scores = Object.keys(vv.scores || {}).map(k => esc(k) + ':' + num(vv.scores[k])).join(' / ');
      h += `<tr><td>${t}</td><td>${esc(ref)}</td><td>${num(vv.n_common)}</td><td>${fb}</td>` +
        `<td class="muted tiny">${scores}</td><td>${esc(vv.best_model)}</td></tr>`;
    });
    h += "</tbody></table></div>";
    ["high", "low", "close"].forEach(t => { if (v[t] && v[t].conclusion) h += `<div class="muted tiny" style="margin-top:4px">${t}: ${esc(v[t].conclusion)}</div>`; });
    const cd = w.common_dates || {};
    h += `<div class="muted tiny" style="margin-top:6px">计划 ${num(w.planned_days)} 日；共同有效日 high/low/close = ${num(cd.high)}/${num(cd.low)}/${num(cd.close)}；参照基准 ${esc(w.reference_model || '-')}；mc_sims ${num(w.mc_sims)}。</div>`;
    h += '<div class="muted tiny" style="margin-top:2px">方法：融合的优劣以“预指定独立基准”为对照（避免在测试集上挑最佳→选择偏差）；“描述性最佳”仅作排名参考，不作统计证据。</div>';
    $("cmpResults").innerHTML = h;
    renderCmpChart(metrics);
  }

  // ---------------- actuals ----------------
  window.predLoadActuals = async function () {
    $("actStatus").textContent = "加载中…";
    try {
      const r = await pfetch(`${API}/actuals?limit=20`).then(x => x.json());
      const arr = r.actuals || [];
      if (!arr.length) { $("actualsResults").innerHTML = '<div class="muted tiny">暂无可回填的预测（次日行情未出现或尚无预测记录）。</div>'; $("actStatus").textContent = ""; return; }
      let h = '<div class="table-wrap"><table><thead><tr><th>代码</th><th>预测asof</th><th>实际日</th><th>实际收盘</th><th>预测P50</th><th>收盘误差</th><th>落入名义P10–P90</th></tr></thead><tbody>';
      arr.forEach(a => {
        const act = a.actual || {};
        h += `<tr><td>${esc(a.code)}</td><td>${esc(a.asof)}</td><td>${esc(a.actual_date)}</td>` +
          `<td>${num(act.close)}</td><td>${num(a.pred_close_p50)}</td><td>${num(a.close_abs_err)}</td>` +
          `<td>${a.close_in_80 ? '<span class="up">是</span>' : '<span class="down">否</span>'}</td></tr>`;
      });
      h += "</tbody></table></div>";
      h += '<div class="muted tiny" style="margin-top:6px">区间为<b>名义 P10–P90</b>（尚未经共形校准为实证 80% 覆盖）；命中率为历史经验统计，非无条件保证。</div>';
      $("actualsResults").innerHTML = h;
      $("actStatus").textContent = "共 " + arr.length + " 条";
    } catch (e) {
      $("actStatus").textContent = "失败：" + e.message;
    }
  };

  // 自适应
  window.addEventListener("resize", function () {
    try { if (window._predChart) window._predChart.resize(); } catch (e) {}
    try { if (window._cmpChart) window._cmpChart.resize(); } catch (e) {}
  });

  // ---------------- 多周期（Multi-Horizon PIT）----------------
  let MH_CFG = null;
  function _localToday() { const d = new Date(), p = n => String(n).padStart(2, "0"); return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()); }
  async function mhInit() {
    const d = $("mhDate"); if (d && !d.value) d.value = _localToday();
    const box = $("mhHorizons");
    if (box && !box.dataset.init) {
      try {
        const r = await pfetch(`${API}/horizons`).then(x => x.json());
        MH_CFG = r;
        const hs = r.horizons || [], dv = r.default_visible || [];
        box.innerHTML = hs.map(h => `<label class="tiny" style="margin-right:12px"><input type="checkbox" value="${esc(h.horizon_id)}" ${dv.includes(h.horizon_id) ? "checked" : ""}> ${esc(h.display_name || h.horizon_id)}</label>`).join("");
      } catch (e) {
        const ALL = ["T+1","T+2","T+3","T+5","T+10","T+20"], DEF = ["T+1","T+3","T+5"];
        box.innerHTML = ALL.map(h => `<label class="tiny" style="margin-right:12px"><input type="checkbox" value="${h}" ${DEF.includes(h) ? "checked" : ""}> ${h}</label>`).join("");
      }
      box.dataset.init = "1";
    }
    const c = $("mhCodes"); if (c && !c.dataset.lb) { c.addEventListener("change", mhLoadAvailable); c.dataset.lb = "1"; }
  }
  async function mhLoadAvailable() {
    const code = ($("mhCodes").value || "").split(/[,，\s]+/).filter(Boolean)[0];
    if (!code) return;
    try {
      const r = await pfetch(`${API}/available-dates?code=${encodeURIComponent(code)}`).then(x => x.json());
      if (r.ok && r.dates && r.dates.length) {
        const di = $("mhDate"); di.min = r.min_date; di.max = r.max_date;
        if (!di.value || di.value < r.min_date || di.value > r.max_date) di.value = r.latest || _localToday();
        const cal = r.calendar || {};
        $("mhNote").innerHTML = `数据可用范围 ${esc(r.min_date)} ~ ${esc(r.max_date)}（最近交易日 ${esc(r.latest)}）；交易日历 ${esc(cal.source || "未知")}${cal.authoritative ? "" : "（非权威，严格模式将拒绝）"}。`;
      }
    } catch (e) { /* ignore */ }
  }
  function fmtRet(x) { return x == null ? "-" : (x * 100).toFixed(2) + "%"; }
  async function mhPollTask(tid, statusEl) {
    const t0 = Date.now();
    while (Date.now() - t0 < 300000) {
      const r = await pfetch(`${API}/multi-horizon/task/${tid}`).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "任务查询失败");
      const st = r.status, pr = r.progress || {};
      if (st === "done") { if (statusEl) statusEl.textContent = "完成"; setMhProgress(100, pr); return r.result; }
      if (st === "error") throw new Error(r.error || "任务失败");
      if (st === "interrupted" || st === "cancelled" || st === "rejected") throw new Error("任务已终止(" + st + ")");
      const pct = (pr.percent != null ? pr.percent : null);
      setMhProgress(pct, pr);
      if (statusEl) {
        let t = "运行中…";
        if (pct != null) t = "运行中 " + pct + "%";
        if (pr.completed != null && pr.total) t += "（" + pr.completed + "/" + pr.total + (pr.current_stock ? "，当前 " + pr.current_stock : "") + "）";
        statusEl.textContent = t;
      }
      await new Promise(res => setTimeout(res, 1200));
    }
    throw new Error("任务超时");
  }
  function setMhProgress(pct, pr) {
    const bar = $("mhProgressBar"), ptxt = $("mhProgressText");
    if (bar && pct != null) bar.style.width = pct + "%";
    if (ptxt) {
      let t = (pct != null ? "进度 " + pct + "%" : "就绪");
      if (pr && pr.completed != null && pr.total) t += "（" + pr.completed + "/" + pr.total + "）";
      if (pr && pr.elapsed != null) t += " · 已耗时 " + pr.elapsed + "s";
      if (pr && pr.current_stock) t += " · 当前 " + pr.current_stock + (pr.current_horizon ? " " + pr.current_horizon : "");
      ptxt.textContent = t;
    }
  }
  window.mhRun = async function () {
    await mhInit();
    const date = $("mhDate").value || _localToday(), mode = $("mhMode").value;
    const codes = ($("mhCodes").value || "").trim().split(/[,，\s]+/).filter(Boolean);
    const hs = [...document.querySelectorAll("#mhHorizons input:checked")].map(x => x.value);
    if (!codes.length) { alert("请输入股票代码"); return; }
    if (!hs.length) { alert("请选择至少一个周期"); return; }
    window._mhT0 = Date.now();
    const bar = $("mhProgressBar"), ptxt = $("mhProgressText"), sum = $("mhSummary");
    if (bar) bar.style.width = "0%";
    if (ptxt) ptxt.textContent = "提交任务…";
    if (sum) sum.innerHTML = '<span class="muted tiny">运行中…</span>';
    $("mhStatus").textContent = "提交任务…";
    $("mhResults").innerHTML = '<div class="loading"><span class="spinner"></span>排队/计算中…</div>';
    try {
      const r = await pfetch(`${API}/multi-horizon/task`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ symbols: codes, base_date: date, horizons: hs, prediction_mode: mode }) }).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "提交失败");
      const result = await mhPollTask(r.task_id, $("mhStatus"));
      if (bar) bar.style.width = "100%";
      mhRender(result);
    } catch (e) {
      $("mhStatus").textContent = "失败：" + e.message;
      if (ptxt) ptxt.textContent = "失败：" + e.message;
      $("mhResults").innerHTML = '<div class="err">' + esc(e.message) + "</div>";
    }
  };
  window.mhSettle = async function () {
    $("mhStatus").textContent = "结算中…";
    try { const r = await pfetch(`${API}/settle`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }).then(x => x.json()); $("mhStatus").textContent = "结算完成：settled=" + (r.settled || 0); }
    catch (e) { $("mhStatus").textContent = "结算失败：" + e.message; }
  };
  function mhRender(r) {
    const rows = r.results || [];
    if (!rows.length) { $("mhResults").innerHTML = '<div class="muted">无结果</div>'; const s0 = $("mhSummary"); if (s0) s0.innerHTML = '<span class="muted tiny">无结果</span>'; return; }
    const _okStocks = rows.filter(e => !e.error).length, _failStocks = rows.length - _okStocks;
    let _cells = 0, _okCells = 0;
    rows.forEach(e => Object.values(e.horizons || {}).forEach(x => { _cells += 1; if (x && x.model_status === "ok") _okCells += 1; }));
    const _elapsed = window._mhT0 ? ((Date.now() - window._mhT0) / 1000).toFixed(1) : "-";
    const _modeLabel = r.mode === "strict_point_in_time" ? "严格历史模拟" : "当前模型回看";
    const _chip = (label, val, color) => `<span style="display:inline-block;padding:6px 10px;margin:0 8px 8px 0;border-radius:8px;background:var(--bg,#0f1622);border:1px solid var(--line,#243040)"><span class="muted tiny">${label}</span> <b style="color:${color || 'inherit'}">${val}</b></span>`;
    const _sumEl = $("mhSummary");
    if (_sumEl) _sumEl.innerHTML = '<div style="margin:2px 0 6px">' + [
      _chip("股票(成功/总)", _okStocks + "/" + rows.length, _failStocks ? "#f59e0b" : "#22c55e"),
      _chip("周期数", (r.horizons || []).length),
      _chip("结果单元(ok/总)", _okCells + "/" + _cells, _okCells < _cells ? "#f59e0b" : "#22c55e"),
      _chip("模式", _modeLabel),
      _chip("严格PIT", r.is_strict_backtest ? "通过" : "否", r.is_strict_backtest ? "#22c55e" : "#94a3b8"),
      _chip("耗时", _elapsed + "s"),
      _chip("来源", r.reused ? "复用已有快照" : "新计算"),
    ].join("") + "</div>";
    const strict = r.is_strict_backtest === true;
    $("mhNote").innerHTML = (r.mode === "strict_point_in_time")
      ? `<span style="color:${strict ? "#22c55e" : "#fbbf24"}">严格历史模拟${strict ? "（通过 PIT 校验）" : "（受限/未通过严格门禁，见各周期原因）"}；仅用基准日之前已成熟样本，非未来函数。</span>`
      : `<span style="color:#fbbf24">当前模型回看（非严格历史回测）：所用分布/模型可能含基准日之后数据，不代表当时真实可获得的预测。</span>`;
    let h = '<div class="muted tiny" style="margin:4px 0">口径：历史基线收益P50 / 历史样本上涨频率(无条件，非当前状态条件概率) / 统计稳定度(启发式，非校准概率)；模型 historical_return_baseline。</div>';
    h += '<div class="table-wrap"><table><thead><tr><th>代码</th><th>周期</th><th>基准日</th><th>目标日</th><th>历史基线收益P50</th><th>历史样本上涨频率</th><th>收益区间</th><th>统计稳定度</th><th>样本数</th><th>校准</th><th>严格</th></tr></thead><tbody>';
    rows.forEach(p => {
      if (p.error && !p.horizons) { h += `<tr><td>${esc(p.code)}</td><td colspan="10" class="down">${esc(p.error)}</td></tr>`; return; }
      Object.keys(p.horizons || {}).forEach(hid => {
        const x = p.horizons[hid] || {};
        const cal = x.calibration_applied ? '<span class="up">校准</span>' : '<span class="muted">名义</span>';
        const iv = (x.ret_lower == null ? "-" : `${fmtRet(x.ret_lower)} ~ ${fmtRet(x.ret_upper)}`);
        let sc = x.is_strict_backtest ? '<span class="up">是</span>' : '<span class="muted">否</span>';
        if (x.strict_eligibility_reasons && x.strict_eligibility_reasons.length) sc += ` <span class="tiny muted">(${esc(x.strict_eligibility_reasons.join(","))})</span>`;
        h += `<tr><td>${esc(p.code)}</td><td>${esc(hid)}</td><td>${esc(x.base_date || "")}</td>` +
          `<td>${esc(x.target_date || "-")}</td><td>${fmtRet(x.expected_return)}</td>` +
          `<td>${x.prob_up == null ? "-" : (x.prob_up * 100).toFixed(1) + "%"}</td>` +
          `<td>${iv}</td><td>${x.confidence_score == null ? "-" : x.confidence_score}</td>` +
          `<td>${x.sample_count == null ? "-" : x.sample_count}</td><td>${cal}</td><td>${sc}</td></tr>`;
      });
    });
    h += "</tbody></table></div>";
    $("mhResults").innerHTML = h;
  }
  document.addEventListener("DOMContentLoaded", mhInit);

  renderSelected();
})();
