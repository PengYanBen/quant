// Stage2 · T+1 次日价格预测前端（独立，不依赖重写全站）
(function () {
  const API = "/api/prediction";
  let selected = [];

  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
  function pct(x) { return (x == null) ? "-" : (x * 100).toFixed(1) + "%"; }
  function num(x) { return (x == null) ? "-" : Number(x).toLocaleString("zh-CN"); }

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

  async function pollTask(tid) {
    const t0 = Date.now();
    while (Date.now() - t0 < 180000) {
      const r = await fetch(`${API}/task/${tid}`).then(x => x.json());
      if (r.status === "done") return r.result;
      if (r.status === "error") throw new Error(r.error || "任务失败");
      $("predStatus").textContent = "运行中…(" + r.status + ")";
      await new Promise(res => setTimeout(res, 1200));
    }
    throw new Error("任务超时");
  }

  window.predRun = async function () {
    if (!selected.length) { alert("请先添加股票代码"); return; }
    $("predStatus").textContent = "提交任务…";
    $("predResults").innerHTML = '<div class="loading"><span class="spinner"></span>预测计算中…</div>';
    try {
      const r = await fetch(`${API}/run`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ codes: selected }),
      }).then(x => x.json());
      if (!r.ok) throw new Error(r.error || "提交失败");
      const result = await pollTask(r.task_id);
      $("predStatus").textContent = "完成";
      renderResults(result);
    } catch (e) {
      $("predStatus").textContent = "失败：" + e.message;
      $("predResults").innerHTML = '<div class="err">' + esc(e.message) + "</div>";
    }
  };

  function renderResults(result) {
    const rows = (result && result.results) || [];
    if (!rows.length) { $("predResults").innerHTML = '<div class="muted">无结果</div>'; return; }
    let h = '<div class="table-wrap"><table><thead><tr><th>代码</th><th>名称</th><th>数据截止</th><th>今收</th>' +
      '<th>收盘(P10/P50/P90)</th><th>最高(P50)</th><th>最低(P50)</th><th>涨/跌/横</th><th>状态</th></tr></thead><tbody>';
    rows.forEach(p => {
      const t = p.targets || {};
      const c = t.close || {}, hi = t.high || {}, lo = t.low || {}, pr = p.probabilities || {};
      const st = p.error ? `<span class="down">${esc(p.error)}</span>` : `<span class="up">OK</span>`;
      h += `<tr><td>${esc(p.code)}</td><td>${esc(p.name)}</td><td>${esc(p.asof)}</td><td>${num(p.current_close)}</td>` +
        `<td>${num(c.p10)} / <b>${num(c.p50)}</b> / ${num(c.p90)}</td>` +
        `<td>${num(hi.p50)}</td><td>${num(lo.p50)}</td>` +
        `<td>${pct(pr.up)} / ${pct(pr.down)} / ${pct(pr.flat)}</td><td>${st}</td></tr>`;
    });
    h += "</tbody></table></div>";
    h += '<div class="muted tiny" style="margin-top:8px">模型：统计基准(Monte Carlo 经验分布)。区间为分位数，已做 LOW≤CLOSE≤HIGH 与涨跌停修正。</div>';
    $("predResults").innerHTML = h;
  }

  // 初始化
  renderSelected();
})();
