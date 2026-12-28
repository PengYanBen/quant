/* 普通用户决策工作台。只展示后端字段，不在浏览器计算买价、股数、收益或回测指标。 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const DICT = window.UX_GLOSSARY || {};
  const STATUS = window.UX_STATUS || {};
  const state = {mode:"simple", horizon:"T+1", payload:null, loading:false,
    wf:null, wfKey:null, wfTrades:[], page:1, pageSize:8, availableDates:[]};

  function esc(v) {
    return String(v == null ? "" : v).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  }
  function isNum(v) { return v !== null && v !== "" && v !== undefined && Number.isFinite(Number(v)); }
  function price(v,n) { return isNum(v) ? Number(v).toLocaleString("zh-CN",{minimumFractionDigits:n==null?3:n,maximumFractionDigits:n==null?3:n}) : null; }
  function money(v) { return isNum(v) ? Number(v).toLocaleString("zh-CN",{minimumFractionDigits:2,maximumFractionDigits:2}) : null; }
  function integer(v) { return isNum(v) ? Number(v).toLocaleString("zh-CN",{maximumFractionDigits:0}) : null; }
  function pct(v,n) { return isNum(v) ? (Number(v)*100).toFixed(n==null?2:n)+"%" : null; }
  function signed(v,f) { if(!isNum(v)) return null; const t=f?f(v):String(v); return Number(v)>0?"+"+t:t; }
  function cls(v) { return isNum(v) ? (Number(v)>0?"pos":Number(v)<0?"neg":"") : ""; }
  function statusText(s) { return STATUS[s] || s || "NOT_AVAILABLE"; }
  function toast(msg,bad) {
    const el=$("toast"); if(!el) return;
    el.textContent=msg; el.style.borderColor=bad?"rgba(239,68,68,.5)":"rgba(34,197,94,.45)";
    el.classList.add("show"); clearTimeout(el._uxTimer);
    el._uxTimer=setTimeout(()=>el.classList.remove("show"),3600);
  }
  function term(key,label) {
    const d=DICT[key], text=label||(d?d.name:key);
    return '<span>'+esc(text)+'</span><button type="button" class="ux-term" data-term="'+esc(key)+'" aria-label="解释'+esc(text)+'">?</button>';
  }
  function source(path,scope) {
    if(!path) return "";
    return '<button type="button" class="ux-source" data-source="'+esc(path)+'" data-scope="'+esc(scope||"decision")+'">来源：后端字段</button>';
  }
  function pill(text,tone) { return '<span class="ux-pill '+esc(tone||"")+'">'+esc(text)+'</span>'; }
  function missing(value,status,fallback) {
    if(value!==null && value!==undefined && value!=="") return false;
    return status||fallback||"NOT_AVAILABLE";
  }
  function metric(key,value,opt) {
    opt=opt||{};
    const miss=missing(value,opt.status,opt.missing);
    let display;
    if(opt.html!=null) display=opt.html;
    else if(miss) {
      const blocked=String(miss).includes("BLOCKED")||String(miss).includes("INSUFFICIENT");
      display='<span class="'+(blocked?"blocked":"na")+'">'+esc(miss)+'</span>';
    } else {
      const formatted=opt.format?opt.format(value):esc(value);
      display=esc(opt.prefix||"")+formatted+esc(opt.suffix||"");
    }
    return '<div class="ux-metric '+(opt.wide?"wide":"")+'">'+
      '<div class="ux-metric-label">'+term(key,opt.label)+'</div>'+
      '<div class="ux-metric-value '+(miss?"":(opt.valueClass||""))+' '+(opt.small?"small":"")+'">'+display+'</div>'+
      (opt.note?'<div class="ux-metric-note">'+esc(opt.note)+'</div>':"")+source(opt.source,opt.scope)+'</div>';
  }
  const REASON_CN={
    entry_lower_bound_not_established:"最高买价可计算，但没有经验证的合理买入下限，因此不展示买价区间。",
    no_entry_value_model:"缺少经验证的入场价值模型，买入下限不能编造。",
    risk_evidence_insufficient:"同身份、同周期的历史风险样本不足，买入计算已阻断。",
    mae_risk_quantile_unavailable:"所选 MAE 分位没有可靠的同身份历史证据，系统没有回退到均值。",
    no_valid_prediction:"没有可用的有效预测分布。",
    t_plus_1_prediction_not_tradable_same_day_no_matching_exit_distribution:"T+1 预测缺少满足 A股 T+1 与退出日对齐条件的可交易分布。",
    planned_exit_target_mismatch:"计划退出日与预测目标日不一致，已拒绝使用不匹配分布。"
  };
  function reasonText(code) {
    if(!code) return "未提供具体原因";
    if(REASON_CN[code]) return REASON_CN[code];
    if(String(code).startsWith("planned_exit(")) return "计划退出日与预测目标日不一致，已拒绝借用不匹配的预测分布。";
    return String(code);
  }
  function fieldDiag(hd,path) {
    return ((hd&&hd.field_status)||{})[path] || null;
  }
  function fieldMetric(hd,path,key,value,opt) {
    opt=Object.assign({},opt||{});
    const d=fieldDiag(hd,path);
    if(d) {
      if(d.value_visible_simple===false && ["BLOCKED","INSUFFICIENT_EVIDENCE","NOT_AVAILABLE"].includes(d.status)) value=null;
      if(value===null||value===undefined||value==="") opt.missing=statusText(d.status||"NOT_AVAILABLE");
      if(d.message_zh) opt.note=d.message_zh;
      opt.reasonCode=d.reason_code;
    }
    return metric(key,value,opt);
  }
  function blockerEvidence(d) {
    if(!d) return "";
    const req=(d.required_evidence||[]).join("；");
    return req ? " 解除条件："+req : "";
  }
  async function getJSON(url) {
    const r=await fetch(url,{credentials:"same-origin"});
    let j; try { j=await r.json(); } catch(e) { throw new Error("服务返回非 JSON（HTTP "+r.status+"）"); }
    if(r.status===401) throw new Error("访问认证已启用，请先在专业模式完成 Token 登录");
    return j;
  }
  function showFeedback(msg,tone,hide) {
    const el=$("uxFeedback");
    if(hide||!msg) { el.hidden=true; el.innerHTML=""; return; }
    el.hidden=false; el.className="ux-feedback";
    el.innerHTML='<div class="ux-alert '+esc(tone||"info")+'">'+esc(msg)+'</div>';
  }
  function syncProfessionalInputs(p) {
    try {
      $("dcSymbol").value=p.symbol;
      $("dcCapital").value=String((p.overview||{}).capital||$("uxCapital").value);
      if($("pcCodesInput")) $("pcCodesInput").value=p.symbol;
      if($("pcDate")) $("pcDate").value=p.base_date||"";
    } catch(e) {}
  }
  function selectedHD() { return ((state.payload||{}).horizons||{})[state.horizon]||null; }

  window.UX={
    setMode(mode) {
      state.mode=mode==="pro"?"pro":"simple";
      $("uxSimpleView").hidden=state.mode!=="simple"; $("uxProView").hidden=state.mode!=="pro";
      $("uxSimpleBtn").classList.toggle("active",state.mode==="simple");
      $("uxProBtn").classList.toggle("active",state.mode==="pro");
      try { localStorage.setItem("quant_ux_mode",state.mode); } catch(e) {}
      if(state.mode==="pro") setTimeout(()=>window.dispatchEvent(new Event("resize")),60);
    },
    setHorizon(hz) {
      if(!["T+1","T+2","T+3"].includes(hz)) return;
      state.horizon=hz;
      document.querySelectorAll("#uxHorizonSeg button, #uxChartHzSeg button").forEach(b=>b.classList.toggle("active",b.dataset.hz===hz));
      $("uxPlanHorizon").textContent=hz+" · 同一条预测分布";
      if(state.payload) { renderDecision(); renderCharts(); }
    },
    useLatestDate() { $("uxBaseDate").value=""; $("uxBaseDateNote").textContent="留空 = 最新交易日；历史日为 qfq 截断估算"; },
    async analyze(ev) {
      if(ev) ev.preventDefault(); if(state.loading) return false;
      const symbol=$("uxSymbol").value.trim(), capital=$("uxCapital").value;
      const baseDate=$("uxBaseDate").value, mq=$("uxMaeQuantile").value;
      if(!/^\d{6}$/.test(symbol)) { showFeedback("请输入 6 位股票代码。","err"); return false; }
      if(!(Number(capital)>0)) { showFeedback("计划投入资金必须大于 0。","err"); return false; }
      state.loading=true; $("uxAnalyzeBtn").disabled=true; $("uxAnalyzeBtn").textContent="计算中…";
      $("uxStatus").textContent="正在生成预测与后端交易计划"; $("uxContent").hidden=true; $("uxLoading").hidden=false;
      showFeedback("","info",true);
      try {
        const params=new URLSearchParams({symbol,capital,horizons:"T+1,T+2,T+3"});
        if(baseDate) params.set("base_date",baseDate); if(mq) params.set("mae_quantile",mq);
        const p=await getJSON("/api/prediction/decision/center?"+params.toString());
        if(!p.ok) {
          let msg=p.error||"决策生成失败";
          if(p.error==="base_date_not_available_or_not_trading") msg="所选日期不是该股票的可用交易日。最近可用日期为 "+(p.latest_available_on_or_before||"未知")+"，请修改基准日。";
          throw new Error(msg);
        }
        state.payload=p; $("uxLoading").hidden=true; $("uxContent").hidden=false;
        UX.setHorizon(state.horizon); renderGlossaryList();
        const hd=(p.horizons||{})[state.horizon]||{};
        $("uxStatus").textContent="完成 · "+(p.name||p.symbol)+" · "+(hd.target_date||"目标日未提供");
        showFeedback(p.historical_as_of
          ? "历史基准日估算使用当前 qfq 数据截断，不是归档 Strict PIT，也不等同于下方 raw 成交价回放。"
          : "当前为最新行情/统计估算；成本为服务器默认费率，OOS 与校准状态见证据标签。",p.historical_as_of?"warn":"info");
        toast("预测与交易计划已生成"); syncProfessionalInputs(p); UX.loadWalkforward(); loadAvailableDates();
      } catch(e) {
        $("uxLoading").hidden=true; $("uxStatus").textContent="失败";
        showFeedback("生成失败："+e.message+"。不会用默认数字替代缺失结果。","err"); toast(e.message,true);
      } finally {
        state.loading=false; $("uxAnalyzeBtn").disabled=false; $("uxAnalyzeBtn").textContent="生成决策计划";
      }
      return false;
    },
    async loadWalkforward() { return loadWalkforward(); },
    wfChanged() { wfChanged(); },
    tradeFilterChanged() { state.page=1; renderTrades(); },
    tradePage(delta) {
      const pages=Math.max(1,Math.ceil(state.wfTrades.length/state.pageSize));
      state.page=Math.min(pages,Math.max(1,state.page+delta)); renderTrades();
    },
    showTradeCost(index) {
      const t=state.wfTrades[index]; if(!t) return;
      openModal("交易费用与成交来源",'<p class="plain">'+esc(t.code)+' · '+esc(t.prediction_date)+' · '+esc(t.status)+'</p>'+
        '<p class="detail">费用由后端按本次回放成本配置列示；净盈亏仍是回放记录字段，不在浏览器重算。</p>'+
        '<pre>'+esc(JSON.stringify({price_basis:t.price_basis,fees:t.fees,entry_cost_total:t.entry_cost_total,exit_net_proceeds:t.exit_net_proceeds,dividend_cash:t.dividend_cash,net_pnl:t.net_pnl,net_return:t.net_return},null,2))+'</pre>');
    },
    openTerm(key) { openTerm(key); },
    openGlossary() {
      UX.setMode("simple"); const details=document.querySelector(".ux-glossary"); if(details) details.open=true;
      $("uxGlossarySearch").focus(); document.querySelector(".ux-glossary").scrollIntoView({behavior:"smooth",block:"center"});
    },
    renderGlossaryList() { renderGlossaryList(); },
    closeModal() { $("uxModal").hidden=true; }
  };
  function renderDecision() {
    const p=state.payload, hd=selectedHD(); if(!p||!hd) return;
    const o=p.overview||{}, ev=p.evidence||{}, q=p.quote||{};
    const buy=hd.buy||{}, sell=hd.sell||{}, risk=hd.risk||{};
    const rawStatus=hd.status||o.decision_status||"NOT_AVAILABLE";
    let title,tone,explanation;
    const exitDateDiag=fieldDiag(hd,"sell.time_exit_date");
    const horizonBlocked=hd.tradable===false || (exitDateDiag&&exitDateDiag.reason_code==="BLOCKED_HORIZON_T1");
    if(!hd.quantiles) {
      title="数据不足，暂不提供交易计划"; tone="err"; explanation=hd.reason||"该周期没有有效预测分布或决策结果。";
    } else if(horizonBlocked) {
      title="周期不匹配：暂不形成可执行卖出计划"; tone="err";
      explanation=(exitDateDiag&&exitDateDiag.message_zh)||"A股 T+1 买入后不能当日卖出；当前预测没有匹配的最早可卖日退出分布。";
    } else if(["INSUFFICIENT_EVIDENCE","BLOCKED","NO_VALID_MODEL_DECISION","NO_PREDICTION"].includes(rawStatus) || (buy.feasible===false && rawStatus!=="ESTIMATE_ONLY")) {
      title=rawStatus==="INSUFFICIENT_EVIDENCE"?"数据不足，暂不买入":"不建议买入 / 等待"; tone="err";
      explanation=reasonText(buy.reason||hd.reason||o.decision_status);
    } else if(buy.feasible && (p.verification_grade||ev.grade)!=="VERIFIED_OOS") {
      title="观望 · 仅有估算买入条件"; tone="warn";
      explanation="后端可以计算最高买价、股数和情景盈亏，但当前不是已验证买入信号。只有价格与风险条件同时满足才进入候选；请勿把估算收益当作承诺。";
    } else if(buy.feasible) {
      title="符合后端已验证买入条件"; tone="ok"; explanation=reasonText(buy.reason||"");
    } else {
      title="暂不买入 / 等待更好条件"; tone="warn"; explanation=reasonText(buy.reason||hd.reason||"买入条件未通过。");
    }
    const reason=buy.reason||hd.reason||o.decision_status;
    $("uxDecisionHero").innerHTML='<div class="ux-hero-top"><div>'+
      '<div class="ux-hero-meta">'+pill((p.symbol||"")+" · "+(p.name||""),"info")+
      pill(p.base_date?"基准日 "+p.base_date:"最新行情",p.historical_as_of?"warn":"")+
      pill(state.horizon+" · 预测目标 "+(hd.prediction_target_date||hd.target_date||"日期未提供"),"")+
      pill("计划入场 "+(hd.entry_date_planned||"日期未提供"),"info")+
      pill("最早可卖 "+(hd.earliest_exit_date||"日期未提供"),"info")+
      pill(statusText(q.price_class||"NOT_AVAILABLE"),q.price_class==="HISTORICAL_QFQ_CLOSE"?"warn":"")+'</div>'+
      '<h2>'+esc(title)+'</h2><p>'+esc(explanation)+'</p>'+
      '<details class="ux-tech-reason"><summary>技术原因、字段状态与所需证据</summary>'+
      '<p><strong>决策说明：</strong>'+esc(reasonText(reason))+'</p>'+
      (exitDateDiag?'<p>'+esc(blockerEvidence(exitDateDiag))+'</p>':'')+
      '<code>'+esc(reason||"未提供原因码")+'</code>　'+source("horizons."+state.horizon+".blocked_fields")+'</details>'+
      '<div class="ux-hero-meta">'+pill("决策状态："+statusText(rawStatus),tone)+
      pill("验证等级："+statusText(p.verification_grade||ev.grade),p.verification_grade==="VERIFIED_OOS"?"ok":"warn")+
      pill("OOS："+statusText(ev.oos_status),"warn")+pill("成本："+statusText(ev.cost_status),"")+
      pill("校准："+statusText(ev.calibration_status),"warn")+'</div>'+
      '<div class="ux-metric-note" style="margin-top:10px">'+esc(ev.not_live_ready_reason||"")+'</div>'+
      '</div><div class="ux-confidence"><div class="ux-grade">'+(p.verification_grade==="VERIFIED_OOS"?"已验证计划 · 仍非下单指令":"估算计划 · 非下单指令")+'</div><small>模型：'+esc((o.adopted_model||{}).model_name||"NOT_AVAILABLE")+
      '<br>版本：'+esc((o.adopted_model||{}).model_version||"NOT_AVAILABLE")+'</small>'+source("overview.adopted_model")+'</div></div>';

    const p50pnl=((sell.scenario_pnl||{}).p50)||{};
    const p50cost=((sell.net_profit_breakdown||{}).p50)||{};
    const hzPath="horizons."+state.horizon;
    $("uxBuyCard").innerHTML='<div class="ux-plan-head"><h3>买入计划</h3><span>后端约束求解</span></div><div class="ux-metrics">'+
      fieldMetric(hd,"buy.reasonable_buy_low","buy_low",buy.reasonable_buy_low,{label:"买入价下限",format:v=>"¥"+price(v),source:hzPath+".buy.reasonable_buy_low"})+
      fieldMetric(hd,"buy.max_acceptable_buy_price","buy_high",buy.max_acceptable_buy_price,{label:"最高可接受买价",format:v=>"¥"+price(v),source:hzPath+".buy.max_acceptable_buy_price"})+
      metric("buy_high",buy.reasonable_buy_high,{label:"估算买入参考价",format:v=>"¥"+price(v),note:"当前仅最高可接受价可计算；没有验证下限时不生成首选挂单价。",source:hzPath+".buy.reasonable_buy_high"})+
      fieldMetric(hd,"buy.order_shares","order_shares",buy.order_shares,{label:"建议买入股数",format:v=>integer(v)+" 股",source:hzPath+".buy.order_shares"})+
      metric("horizon",o.capital,{label:"计划投入资金",format:v=>"¥"+money(v),source:"overview.capital"})+
      metric("fees",p50cost.buy_amount,{label:"P50 情景买入总支出",format:v=>"¥"+money(v),note:"含买入费用；不是资金上限",source:hzPath+".sell.net_profit_breakdown.p50.buy_amount"})+
      '</div>';

    const exitPlan=sell.exit_tranches||{};
    const ratioDiag=fieldDiag(hd,"sell.exit_tranches.recommended_ratio");
    const ratioVerified=ratioDiag&&ratioDiag.status==="VERIFIED"&&isNum(exitPlan.recommended_ratio);
    $("uxSellCard").innerHTML='<div class="ux-plan-head"><h3>卖出计划</h3><span>止盈止损不保证成交</span></div><div class="ux-metrics">'+
      fieldMetric(hd,"sell.take_profit_1","tp1",sell.take_profit_1,{label:"第一止盈价",format:v=>"¥"+price(v),source:hzPath+".sell.take_profit_1"})+
      fieldMetric(hd,"sell.take_profit_2","tp2",sell.take_profit_2,{label:"第二止盈价",format:v=>"¥"+price(v),source:hzPath+".sell.take_profit_2"})+
      fieldMetric(hd,"sell.stop_loss_price","stop_loss",sell.stop_loss_price,{label:"止损价",format:v=>"¥"+price(v),source:hzPath+".sell.stop_loss_price"})+
      fieldMetric(hd,"sell.time_exit_date","exit_date",sell.time_exit_date,{label:"计划退出日期",format:v=>esc(v),source:hzPath+".sell.time_exit_date"})+
      fieldMetric(hd,"sell.exit_tranches.recommended_ratio","sell_ratio",ratioVerified?exitPlan.recommended_ratio:null,{
        label:"建议卖出股数 / 比例",format:v=>pct(v),wide:true,
        note:ratioVerified?"仅展示后端已验证比例；仍不保证成交。":"不默认 50/50；历史整仓退出只是回测规则。",
        source:hzPath+".sell.exit_tranches"})+
      '</div>';

    $("uxReturnCard").innerHTML='<div class="ux-plan-head"><h3>预计收益与风险</h3><span class="ux-pill warn">ESTIMATED</span></div><div class="ux-metrics">'+
      fieldMetric(hd,"sell.scenario_pnl","expected_pnl",p50pnl.net_pnl,{label:"P50 中性情景净利润（非期望）",format:v=>signed(v,x=>"¥"+money(x)),valueClass:cls(p50pnl.net_pnl),source:hzPath+".sell.scenario_pnl.p50.net_pnl"})+
      fieldMetric(hd,"sell.scenario_pnl","net_return",p50pnl.net_return,{label:"P50 中性情景净收益率（非期望）",format:v=>signed(v,x=>pct(x)),valueClass:cls(p50pnl.net_return),source:hzPath+".sell.scenario_pnl.p50.net_return"})+
      fieldMetric(hd,"buy.expected_net_return","expected_return",buy.expected_net_return,{label:"概率加权期望净收益率",format:v=>signed(v,x=>pct(x)),source:hzPath+".buy.expected_net_return"})+
      metric("fees",p50cost.total_cost,{label:"P50 交易成本合计",format:v=>"¥"+money(v),note:"佣金、印花税、过户费、滑点等；以明细为准",source:hzPath+".sell.net_profit_breakdown.p50.total_cost"})+
      metric("stop_loss",buy.loss_amt,{label:"止损参考亏损额",format:v=>"¥"+money(v),valueClass:"neg",source:hzPath+".buy.loss_amt"})+
      metric("mae",risk.risk_reward_ratio,{label:"风险收益比",format:v=>Number(v).toFixed(3),note:"后端风险模型输出，不是盈利概率",source:hzPath+".risk.risk_reward_ratio"})+
      metric("net_return",o.potential_loss_rate,{label:"潜在亏损 / 计划资金",format:v=>pct(v),valueClass:"neg",source:"overview.potential_loss_rate"})+
      '</div>';
    renderScenarios(hd);
  }

  function renderScenarios(hd) {
    const sell=hd.sell||{}, pnl=sell.scenario_pnl||{};
    const costs=((sell.net_profit_breakdown||{}).p50)||{};
    const defs=[{key:"p10",name:"悲观情景",ref:"P10",term:"p10"},
      {key:"p50",name:"中性情景",ref:"P50",term:"p50"},{key:"p90",name:"乐观情景",ref:"P90",term:"p90"}];
    const hzPath="horizons."+state.horizon;
    const pnlDiag=fieldDiag(hd,"sell.scenario_pnl");
    const hidePnl=pnlDiag&&pnlDiag.value_visible_simple===false&&["BLOCKED","INSUFFICIENT_EVIDENCE"].includes(pnlDiag.status);
    const cards=defs.map(d=>{
      const x=hidePnl?{}:(pnl[d.key]||{});
      return '<div class="ux-scenario"><div class="name">'+term(d.term,d.name+" · "+d.ref)+'</div>'+
        '<div class="price">'+(hidePnl?"已阻断":(isNum(x.terminal_price)?"¥"+price(x.terminal_price):"暂无数据"))+'</div>'+
        '<div class="pnl '+cls(x.net_pnl)+'">'+(hidePnl?"不展示":(isNum(x.net_pnl)?signed(x.net_pnl,v=>"¥"+money(v)):"无法计算"))+'</div>'+
        '<div class="ret">'+(hidePnl?"周期或上游条件不满足":(isNum(x.net_return)?signed(x.net_return,v=>pct(x.net_return)):"收益率未提供"))+'</div>'+
        source(hzPath+".sell.scenario_pnl."+d.key)+'</div>';
    }).join("");
    const feeItems=[["买入佣金",costs.commission_buy],["卖出佣金",costs.commission_sell],
      ["印花税（卖出）",costs.stamp_tax],["买入过户费",costs.transfer_fee_buy],
      ["卖出过户费",costs.transfer_fee_sell],["买入滑点",costs.buy_slippage],
      ["卖出滑点",costs.sell_slippage],["固定费用",costs.fixed_fee]];
    const feeHtml=feeItems.map(f=>'<span>'+esc(f[0])+'：<b>'+(isNum(f[1])?"¥"+money(f[1]):"NOT_AVAILABLE")+'</b></span>').join("　·　");
    $("uxScenarioCard").innerHTML='<div class="ux-scenario-head"><h3>'+term("scenarios","三种价格情景（非概率加权）")+'</h3><span class="ux-pill">均为估算</span></div>'+
      '<div class="ux-scenario-grid">'+cards+'</div><div class="ux-cost-line"><strong>P50 成本明细：</strong>'+feeHtml+
      '<br>预计净利润使用上述服务器默认费率与滑点；实际券商账单可能不同。'+source(hzPath+".sell.net_profit_breakdown.p50")+'</div>';
  }
  function getChart(id) {
    const el=$(id); if(!el||typeof echarts==="undefined") return null;
    el.innerHTML=""; if(el._uxChart) { try { el._uxChart.dispose(); } catch(e) {} }
    el._uxChart=echarts.init(el,"dark"); return el._uxChart;
  }
  function chartEmpty(id,msg) {
    const el=$(id); if(!el) return;
    if(el._uxChart) { try { el._uxChart.dispose(); } catch(e) {} el._uxChart=null; }
    el.innerHTML='<div class="ux-empty">'+esc(msg)+'</div>';
  }
  function renderCharts() {
    const p=state.payload, hd=selectedHD(); if(!p||!hd) return;
    const q=hd.quantiles||{}, history=((p.chart||{}).history||[]).slice(-90), target=hd.target_date;
    if(!q.close&&!history.length) chartEmpty("uxHistoryChart","NOT_AVAILABLE：该周期没有历史价格或预测分布。");
    else {
      const chart=getChart("uxHistoryChart");
      if(chart) {
        const series=[{name:"历史实际收盘价",type:"line",data:history.map(x=>[x.date,x.close]),
          showSymbol:false,smooth:false,lineStyle:{color:"#60a5fa",width:2},itemStyle:{color:"#60a5fa"},connectNulls:false}];
        ["p10","p50","p90"].forEach(k=>{
          if(q.close&&isNum(q.close[k])&&target) {
            const colors={p10:"#fbbf24",p50:"#e2e8f0",p90:"#f87171"};
            series.push({name:"预测 "+k.toUpperCase()+"（单点）",type:"scatter",data:[[target,q.close[k]]],
              symbolSize:k==="p50"?11:8,itemStyle:{color:colors[k]},z:5});
          }
        });
        chart.setOption({backgroundColor:"transparent",animationDuration:350,
          tooltip:{trigger:"axis",backgroundColor:"#111827",borderColor:"#334155",textStyle:{color:"#e5e7eb"}},
          legend:{top:0,textStyle:{color:"#94a3b8",fontSize:10},type:"scroll"},
          grid:{left:58,right:24,top:48,bottom:44},
          xAxis:{type:"time",name:"日期",nameTextStyle:{color:"#64748b"},axisLabel:{color:"#8290a3"},axisLine:{lineStyle:{color:"#334155"}},splitLine:{show:false}},
          yAxis:{type:"value",name:"元",scale:true,nameTextStyle:{color:"#64748b"},axisLabel:{color:"#8290a3"},splitLine:{lineStyle:{color:"rgba(148,163,184,.1)"}}},
          series},true);
      }
      const firstDate=history.length?history[0].date:null, lastDate=history.length?history[history.length-1].date:null;
      $("uxHistoryCaption").textContent=(firstDate&&lastDate?"历史区间 "+firstDate+" 至 "+lastDate+"；":"")+(target
        ? "预测目标日 "+target+"。蓝线是历史实际收盘价；三个散点是预测终点收盘分位，不代表预测路径，也不表示一定会到达。"
        : "目标预测日期 NOT_AVAILABLE，因此只显示历史实际价格，不绘制预测点。");
    }
    if(!q.low&&!q.close&&!q.high) {
      chartEmpty("uxDistributionChart","NOT_AVAILABLE：该周期缺少 high / low / close 预测分布。");
      $("uxDistributionCaption").textContent="数据不足，不以 0 或示例值代替。";
    } else {
      const chart=getChart("uxDistributionChart");
      if(chart) {
        const cats=["最低价分布","收盘价分布","最高价分布"];
        const vals=k=>[q.low&&q.low[k],q.close&&q.close[k],q.high&&q.high[k]];
        chart.setOption({backgroundColor:"transparent",animationDuration:350,
          tooltip:{trigger:"axis",backgroundColor:"#111827",borderColor:"#334155",textStyle:{color:"#e5e7eb"}},
          legend:{top:0,textStyle:{color:"#94a3b8",fontSize:10}},grid:{left:52,right:16,top:48,bottom:42},
          xAxis:{type:"category",data:cats,axisLabel:{color:"#94a3b8",fontSize:10},axisLine:{lineStyle:{color:"#334155"}}},
          yAxis:{type:"value",name:"元",scale:true,nameTextStyle:{color:"#64748b"},axisLabel:{color:"#8290a3"},splitLine:{lineStyle:{color:"rgba(148,163,184,.1)"}}},
          series:[{name:"P10",type:"bar",data:vals("p10"),itemStyle:{color:"#f59e0b"}},
            {name:"P50",type:"bar",data:vals("p50"),itemStyle:{color:"#60a5fa"}},
            {name:"P90",type:"bar",data:vals("p90"),itemStyle:{color:"#f87171"}}]},true);
      }
      $("uxDistributionCaption").textContent="预测目标日 "+(target||"NOT_AVAILABLE")+"，周期 "+state.horizon+"。P10/P50/P90 描述预测分布；最高/最低字段的路径口径以后端 path_meta 为准。P90 不等于 90% 上涨或触达概率。";
    }
  }

  async function loadAvailableDates() {
    const symbol=$("uxSymbol").value.trim(); if(!/^\d{6}$/.test(symbol)) return;
    try {
      const j=await getJSON("/api/prediction/available-dates?code="+encodeURIComponent(symbol));
      if(!j.ok) return;
      state.availableDates=j.dates||[];
      $("uxDateList").innerHTML=state.availableDates.slice(-120).map(d=>'<option value="'+esc(d)+'">').join("");
      if(j.latest) {
        $("uxBaseDate").max=j.latest;
        if(!$("uxBaseDate").value) $("uxBaseDateNote").innerHTML="最新可用："+esc(j.latest)+' · <a href="#" onclick="UX.useLatestDate();return false">使用最新</a>';
      }
    } catch(e) {}
  }

  async function loadWalkforward() {
    const code=(state.payload&&state.payload.symbol)||$("uxSymbol").value.trim();
    if(!/^\d{6}$/.test(code)) return;
    $("uxWfFeedback").hidden=false; $("uxWfFeedback").className="ux-alert info";
    $("uxWfFeedback").textContent="正在读取 "+code+" 的真实历史 walk-forward 摘要与逐笔交易…";
    $("uxWfContent").hidden=true;
    try {
      const j=await getJSON("/api/prediction/walkforward/report?code="+encodeURIComponent(code));
      if(!j.ok) {
        const avail=(j.available_codes||[]).join("、");
        $("uxWfFeedback").className="ux-alert warn";
        $("uxWfFeedback").textContent=j.reason==="code_not_in_bundled_walkforward"
          ? "NOT_AVAILABLE：仓库当前只随附 "+(avail||"无")+" 的历史交易明细。可按文档运行该股票的 walk-forward 回放并导出，不用示例数据代替。"
          : "历史数据暂不可用："+(j.reason||j.error||"未知原因");
        state.wf=null; return;
      }
      state.wf=j; state.wfKey=null; $("uxWfFeedback").hidden=true; $("uxWfContent").hidden=false; populateWfSelectors();
    } catch(e) {
      $("uxWfFeedback").className="ux-alert err"; $("uxWfFeedback").textContent="历史验证读取失败："+e.message;
    }
  }
  function parseKey(k) { const a=String(k||"").split("|"); return {model:a[0],horizon:a[1],risk:a[2]}; }
  function wfKeys() { return Object.keys((state.wf&&state.wf.trade_details)||(state.wf&&state.wf.strategies)||{}); }
  function populateWfSelectors() {
    const keys=wfKeys();
    if(!keys.length) { $("uxWfFeedback").hidden=false; $("uxWfFeedback").className="ux-alert warn"; $("uxWfFeedback").textContent="NOT_AVAILABLE：回放中没有策略结果。"; return; }
    const models=[...new Set(keys.map(k=>parseKey(k).model))];
    const horizons=[...new Set(keys.map(k=>parseKey(k).horizon))];
    const risks=[...new Set(keys.map(k=>parseKey(k).risk))];
    $("uxWfModel").innerHTML=models.map(x=>'<option value="'+esc(x)+'">'+esc(x)+"</option>").join("");
    $("uxWfHorizon").innerHTML=horizons.map(x=>'<option value="'+esc(x)+'">'+esc(x)+"</option>").join("");
    $("uxWfRisk").innerHTML=risks.map(x=>'<option value="'+esc(x)+'">'+esc(x)+"</option>").join("");
    if(!state.wfKey||!keys.includes(state.wfKey)) {
      const withTrades=keys.filter(k=>{
        const d=state.wf.trade_details[k];
        return d&&((d.trades||[]).length>0||((d.metrics||{}).n_entries||0)>0);
      });
      state.wfKey=withTrades[0]||keys.find(k=>k.startsWith("statistical_mc|T+2|p75"))||keys[0];
    }
    const sel=parseKey(state.wfKey);
    $("uxWfModel").value=sel.model; $("uxWfHorizon").value=sel.horizon; $("uxWfRisk").value=sel.risk;
    renderWalkforward();
  }
  function wfChanged() {
    if(!state.wf) return;
    const model=$("uxWfModel").value,horizon=$("uxWfHorizon").value,risk=$("uxWfRisk").value,keys=wfKeys();
    let key=[model,horizon,risk].join("|");
    if(!keys.includes(key)) key=keys.find(k=>{const p=parseKey(k);return p.model===model&&p.horizon===horizon;});
    if(!key) key=keys.find(k=>{const p=parseKey(k);return p.model===model&&p.risk===risk;});
    if(!key) { toast("该模型/周期/风险组合没有回放结果",true); populateWfSelectors(); return; }
    state.wfKey=key; const p=parseKey(key);
    $("uxWfModel").value=p.model; $("uxWfHorizon").value=p.horizon; $("uxWfRisk").value=p.risk;
    state.page=1; renderWalkforward();
  }
  function wfStat(termKey,label,value,opt) {
    opt=opt||{};
    let display=opt.display!=null?opt.display:((value!=null||opt.zeroOkay)?(opt.format?opt.format(value):esc(value)):"NOT_AVAILABLE");
    if(opt.display==null&&value==null&&opt.zeroOkay&&!opt.format) display="0";
    return '<div class="ux-stat"><div class="k">'+term(termKey,label)+'</div><div class="v '+esc(opt.cls||"")+'">'+display+'</div>'+
      (opt.source?source(opt.source,"wf"):"")+'</div>';
  }
  const WF_BLOCK_CN={
    APPROVED:"通过买入与日期门控",
    BLOCKED_HORIZON_T1:"T+1 买入后不可当日卖出，且无匹配退出分布",
    EXIT_DISTRIBUTION_MISMATCH:"计划退出日与预测目标日不匹配",
    RISK_EVIDENCE_INSUFFICIENT:"风险证据不足",
    MAE_SAMPLE_INSUFFICIENT:"MAE 分位样本不足",
    MAE_EVIDENCE_MISSING:"MAE 证据缺失",
    MAE_VERSION_INCONSISTENT:"MAE 计算版本不一致",
    BUY_CONSTRAINTS_NOT_SATISFIED:"买入约束无可行解",
    P10_RISK_LIMIT_FAILED:"P10 悲观情景超过亏损上限",
    UNKNOWN:"旧导出缺少结构化阻断原因"
  };
  function renderWfBlockers(p) {
    const el=$("uxWfBlockers"); if(!el) return;
    const all=(state.wf&&state.wf.decision_diagnostics)||{};
    const gates=((all.by_horizon)||{})[p.horizon]||{};
    const entries=Object.entries(gates);
    if(!entries.length) { el.innerHTML=""; return; }
    const labels=entries.map(([code,count])=>"<span>"+esc(WF_BLOCK_CN[code]||reasonText(code))+"：<b>"+integer(count)+"</b></span>").join("");
    el.innerHTML='<details class="ux-blocker-details"><summary>该周期决策为什么批准 / 阻断（'+esc(p.model)+'）</summary>'+
      '<div class="ux-blocker-counts">'+labels+'</div>'+
      '<p class="detail">计数按风险口径展开；同一样本的 mean/p50/p75/p90/p95 是不同决策记录。买入下限、TP2 和分批比例还有各自独立的证据状态，不以这里的批准数代替。</p>'+
      '<pre>'+esc(JSON.stringify({selected_horizon:p.horizon,approval_block_counts:gates,risk_reason_counts:all.risk_reason_counts||{},blocked_field_reason_counts:all.blocked_field_reason_counts||{}},null,2))+'</pre></details>';
  }
  function renderWalkforward() {
    const wf=state.wf,key=state.wfKey; if(!wf||!key) return;
    const detail=(wf.trade_details||{})[key]||{}, m=detail.metrics||(wf.strategies||{})[key]||{}, p=parseKey(key);
    const closedCount=m.closed_trade_count||0;
    const noEntries=!m.n_entries;
    const noClosed=!closedCount;
    const performanceStatus=m.trading_performance_status;
    const fillDisplay=isNum(m.fill_rate_of_approved_decisions)?pct(m.fill_rate_of_approved_decisions):
      ((m.approved_decision_count||0)===0?"无批准信号":"无成交，无法计算");
    const winDisplay=noClosed?"无已平仓，无法评价":pct(m.win_rate);
    const pnlDisplay=performanceStatus==="EVALUATED"
      ? signed(m.evaluated_net_pnl,v=>"¥"+money(v))
      : (noEntries?"无成交，收益无法评价":"无已平仓，已实现收益无法评价");
    const ddDisplay=noEntries?"无成交，无法评价":
      (isNum(m.evaluated_max_drawdown)?"¥"+money(m.evaluated_max_drawdown):"暂无评价");
    const ddPctDisplay=noEntries?"无成交，无法评价":
      (isNum(m.evaluated_max_drawdown_pct)?pct(m.evaluated_max_drawdown_pct):"暂无评价");
    $("uxWfSummary").innerHTML=
      wfStat("actual_trade","已平仓交易数",m.closed_trade_count,{format:v=>integer(v)+" 笔",source:"trade_details."+key+".metrics.closed_trade_count",zeroOkay:true})+
      wfStat("fill_rate","成交（含期末持仓）",m.n_entries,{format:v=>integer(v)+" 笔",source:"strategies."+key+".n_entries",zeroOkay:true})+
      wfStat("fill_rate","未成交批准信号",m.unfilled_approved_count,{format:v=>integer(v)+" 个",source:"trade_details."+key+".metrics.unfilled_approved_count",zeroOkay:true})+
      wfStat("fill_rate","批准信号成交率",null,{display:fillDisplay,source:"strategies."+key+".fill_rate_of_approved_decisions"})+
      wfStat("win_rate","盈利 / 亏损笔数",null,{display:noClosed?"无已平仓":(m.winning_trade_count+" / "+m.losing_trade_count),source:"trade_details."+key+".metrics"})+
      wfStat("win_rate","胜率（仅已平仓）",null,{display:winDisplay,source:"strategies."+key+".win_rate"})+
      wfStat("net_pnl","累计已实现净盈亏",null,{display:pnlDisplay,cls:cls(m.evaluated_net_pnl),source:"strategies."+key+".total_realized_pnl"})+
      wfStat("max_drawdown","最大回撤金额",null,{display:ddDisplay,cls:"neg",source:"strategies."+key+".max_drawdown"})+
      wfStat("max_drawdown","最大回撤比例",null,{display:ddPctDisplay,cls:"neg",source:"strategies."+key+".max_drawdown_pct"});
    renderWfBlockers(p);
    const acc=((wf.accuracy||{})[(p.model+"|"+p.horizon)])||{}, close=acc.close||{};
    const coverage=((acc.target_intervals||{}).close||{});
    $("uxWfAccuracy").innerHTML=
      wfStat("mae","收盘 MAE",close.mae,{format:v=>price(v,4),source:"accuracy."+p.model+"|"+p.horizon+".close.mae"})+
      wfStat("rmse","收盘 RMSE",close.rmse,{format:v=>price(v,4),source:"accuracy."+p.model+"|"+p.horizon+".close.rmse"})+
      wfStat("direction_accuracy","方向准确率",acc.direction_accuracy,{format:v=>pct(v),source:"accuracy."+p.model+"|"+p.horizon+".direction_accuracy"})+
      wfStat("coverage","收盘 80% 区间覆盖率",coverage.coverage80,{format:v=>pct(v),source:"accuracy."+p.model+"|"+p.horizon+".target_intervals.close.coverage80"});
    const win=wf.windows||{},data=wf.data||{},checks=wf.leakage_checks||{};
    $("uxWfNote").innerHTML='<strong>预测准确率 ≠ 策略盈利能力。</strong> MAE/RMSE/覆盖率只描述预测；净盈亏还取决于买价、是否成交、仓位、退出规则、费用和滑点。'+
      ' 当前策略 <b>'+esc(key)+'</b>，窗口 '+esc(win.evaluation_prediction_start||"?")+' 至 '+esc(win.evaluation_prediction_end||"?")+
      '；数据末日 '+esc(data.actual_date_max||"?")+'；泄漏检查 '+(checks.passed?"通过":"未通过/未提供")+
      '。成交样本很少时不能据此宣称策略有效。'+source("windows")+source("leakage_checks");
    renderValidationCharts(p);
    state.wfTrades=detail.trades||[]; state.page=1; renderTrades();
    const skips=detail.entry_skip_reasons||{},portSkips=detail.portfolio_unfilled_by_reason||{};
    $("uxWfSkipReasons").textContent=(Object.keys(skips).length||Object.keys(portSkips).length)
      ? "未成交/跳过原因（后端计数）："+Object.entries(skips).map(([k,v])=>k+"="+v).join("；")+
        (Object.keys(portSkips).length?"；组合层："+Object.entries(portSkips).map(([k,v])=>k+"="+v).join("；"):"")
      : "该策略没有记录到入场跳过原因；无成交不等于盈利。";
  }
  function renderValidationCharts(p) {
    const wf=state.wf, model=p.model, horizon=p.horizon, key=model+"|"+horizon;
    const series=(wf.validation_series||{})[key];
    $("uxValidationSource").innerHTML=source("validation_series."+key,"wf");
    $("uxAccuracySource").innerHTML=source("accuracy."+model,"wf");
    if(!series || !(series.points||[]).length) {
      chartEmpty("uxValidationChart","NOT_AVAILABLE：该模型与周期没有可投影的历史预测/实际收盘序列。");
      $("uxValidationCaption").textContent="没有历史逐点数据；不以示例折线代替。";
    } else {
      const chart=getChart("uxValidationChart");
      const points=series.points||[], val=(x,k)=>isNum(x[k])?x[k]:null;
      if(chart) {
        const dates=points.map(x=>x.target_date);
        const mk=(name,k,color,width,type)=> ({name,type:type||"line",data:points.map(x=>[x.target_date,val(x,k)]),
          showSymbol:false,connectNulls:false,lineStyle:{color,width:width||1.5,type:k==="actual_close"?"solid":(k==="p50"?"solid":"dashed")},
          itemStyle:{color},smooth:false});
        chart.setOption({backgroundColor:"transparent",animationDuration:350,
          tooltip:{trigger:"axis",backgroundColor:"#111827",borderColor:"#334155",textStyle:{color:"#e5e7eb"}},
          legend:{top:0,textStyle:{color:"#94a3b8",fontSize:10},type:"scroll"},
          grid:{left:58,right:20,top:48,bottom:48},
          xAxis:{type:"category",data:dates,name:"目标日",nameTextStyle:{color:"#64748b"},axisLabel:{color:"#8290a3",hideOverlap:true},axisLine:{lineStyle:{color:"#334155"}}},
          yAxis:{type:"value",name:"元 · qfq",scale:true,nameTextStyle:{color:"#64748b"},axisLabel:{color:"#8290a3"},splitLine:{lineStyle:{color:"rgba(148,163,184,.1)"}}},
          series:[mk("实际收盘（qfq）","actual_close","#60a5fa",2.2),mk("预测 P50","p50","#e2e8f0",1.6),
            mk("预测 P10","p10","#fbbf24",1.1),mk("预测 P90","p90","#f87171",1.1)]},true);
      }
      $("uxValidationCaption").textContent="目标日范围 "+(series.target_date_min||"NOT_AVAILABLE")+" 至 "+(series.target_date_max||"NOT_AVAILABLE")+
        "，共 "+series.point_count+" 个预测点。蓝线为已发生的 qfq 实际收盘，其余为当时预测分位；实际与预测使用同一 qfq 口径。历史预测对照不代表未来收益。";
    }

    const rows=["T+1","T+2","T+3"].map(hz=>{
      const a=(wf.accuracy||{})[model+"|"+hz]||{}, c=a.close||{}, ci=(a.target_intervals||{}).close||{};
      return {hz,mae:isNum(c.mae)?c.mae:null,rmse:isNum(c.rmse)?c.rmse:null,
        coverage:isNum(ci.coverage80)?ci.coverage80:(isNum(c.coverage80)?c.coverage80:null)};
    }).filter(x=>x.mae!==null||x.coverage!==null);
    if(!rows.length) {
      chartEmpty("uxAccuracyChart","NOT_AVAILABLE：该模型没有后端 MAE / 区间覆盖汇总。");
      $("uxAccuracyCaption").textContent="缺少误差或覆盖指标；不由前端根据逐点数据重算。";
    } else {
      const chart=getChart("uxAccuracyChart");
      if(chart) chart.setOption({backgroundColor:"transparent",animationDuration:350,
        tooltip:{trigger:"axis",backgroundColor:"#111827",borderColor:"#334155",textStyle:{color:"#e5e7eb"}},
        legend:{top:0,textStyle:{color:"#94a3b8",fontSize:10}},
        grid:{left:56,right:58,top:48,bottom:42},
        xAxis:{type:"category",data:rows.map(x=>x.hz),axisLabel:{color:"#94a3b8"},axisLine:{lineStyle:{color:"#334155"}}},
        yAxis:[{type:"value",name:"MAE（元）",scale:true,nameTextStyle:{color:"#64748b"},axisLabel:{color:"#8290a3"},splitLine:{lineStyle:{color:"rgba(148,163,184,.1)"}}},
          {type:"value",name:"覆盖率",min:0,max:1,nameTextStyle:{color:"#64748b"},axisLabel:{color:"#8290a3",formatter:v=>Math.round(v*100)+"%"},splitLine:{show:false}}],
        series:[{name:"收盘 MAE",type:"bar",data:rows.map(x=>x.mae),itemStyle:{color:"#60a5fa"},barMaxWidth:42},
          {name:"收盘 80% 区间覆盖率",type:"line",yAxisIndex:1,data:rows.map(x=>x.coverage),connectNulls:false,
            lineStyle:{color:"#34d399",width:2},itemStyle:{color:"#34d399"},symbolSize:8}]},true);
      const win=wf.windows||{};
      $("uxAccuracyCaption").textContent="模型 "+model+"，评估预测窗口 "+(win.evaluation_prediction_start||"?")+" 至 "+(win.evaluation_prediction_end||"?")+
        "。柱形直接使用后端 close.mae；折线使用 close 目标区间 coverage80。覆盖率不是胜率，MAE 更低也不等于策略更赚钱。";
    }
  }

  function renderTrades() {
    if(!state.wf) return;
    const q=($("uxTradeSearch").value||"").trim().toLowerCase(), status=$("uxTradeStatus").value;
    state.filtered=state.wfTrades.filter(t=>{
      if(status&&t.status!==status) return false;
      if(!q) return true;
      return [t.prediction_date,t.code,t.model,t.model_version,t.horizon,t.risk_quantile,t.status,t.exit_reason].join(" ").toLowerCase().includes(q);
    });
    const pages=Math.max(1,Math.ceil(state.filtered.length/state.pageSize));
    state.page=Math.min(pages,Math.max(1,state.page));
    const start=(state.page-1)*state.pageSize, rows=state.filtered.slice(start,start+state.pageSize);
    $("uxTradeBody").innerHTML=rows.map(t=>{
      const globalIndex=state.wfTrades.indexOf(t);
      const predRaw=isNum(t.predicted_buy_price_raw)?"¥"+price(t.predicted_buy_price_raw,4):"NOT_AVAILABLE";
      const predQfq=isNum(t.predicted_buy_price_qfq)?"qfq ¥"+price(t.predicted_buy_price_qfq,3):"qfq NA";
      const fees=t.fees&&isNum(t.fees.total)?"¥"+money(t.fees.total):"NOT_AVAILABLE";
      const net=t.net_pnl;
      return '<tr><td><b>'+esc(t.prediction_date||"NOT_AVAILABLE")+'</b><span class="ux-sub">'+esc(t.code||"")+'</span></td>'+
        '<td>'+esc(t.model||"NA")+'<span class="ux-sub">'+esc(t.model_version||"版本 NA")+'</span></td>'+
        '<td>'+esc(t.horizon||"NA")+'<span class="ux-sub">'+esc(t.risk_quantile||"NA")+'</span></td>'+
        '<td>'+predRaw+'<span class="ux-sub">'+predQfq+'</span></td>'+
        '<td>'+(isNum(t.actual_entry_price)?"¥"+price(t.actual_entry_price,4):"NOT_AVAILABLE")+
          '<span class="ux-sub">'+esc(t.actual_entry_date||"")+' · '+(isNum(t.actual_buy_shares)?integer(t.actual_buy_shares)+" 股":"股数 NA")+(t.actual_buy_shares_source==="legacy_fallback_equal_to_exit_shares"?" · 旧记录按退出股数列示":"")+'</span></td>'+
        '<td>'+(isNum(t.actual_sell_price)?"¥"+price(t.actual_sell_price,4):"NOT_AVAILABLE")+
          '<span class="ux-sub">'+esc(t.actual_sell_date||"尚未卖出")+' · '+(isNum(t.actual_sell_shares)?integer(t.actual_sell_shares)+" 股":"未平仓")+'</span></td>'+
        '<td>'+fees+(t.fees?'<button class="ux-source" type="button" onclick="UX.showTradeCost('+globalIndex+')">费用明细</button>':"")+'</td>'+
        '<td class="num '+cls(net)+'"><b>'+(isNum(net)?signed(net,v=>"¥"+money(v)):"NOT_AVAILABLE")+'</b>'+
          '<span class="ux-sub">'+(isNum(t.net_return)?signed(t.net_return,v=>pct(v)):"收益率 NA")+'</span></td>'+
        '<td>'+pill(statusText(t.status),t.status==="CLOSED"?"ok":"warn")+
          '<span class="ux-sub">'+esc(t.exit_reason||t.stop_status||"未退出")+'</span></td></tr>';
    }).join("");
    $("uxTradeEmpty").hidden=rows.length>0;
    $("uxTradeEmpty").textContent=state.wfTrades.length
      ? "没有符合搜索/筛选条件的交易记录。"
      : "NOT_AVAILABLE：该策略在当前窗口没有已成交或期末持仓记录。无成交时不把净盈亏写成 0，也不计算胜率。";
    $("uxPageInfo").textContent="第 "+state.page+" / "+pages+" 页 · 共 "+state.filtered.length+" 条";
  }

  function openTerm(key) {
    const d=DICT[key]; if(!d) return;
    openModal(d.name,'<p class="plain">'+esc(d.plain)+'</p><p class="detail">'+esc(d.detail)+'</p>');
  }
  function resolvePath(obj,path) { return String(path).split(".").reduce((acc,key)=>acc==null?undefined:acc[key],obj); }
  function openSource(path,scope) {
    let value;
    try { value=resolvePath(scope==="wf"?state.wf:state.payload,path); } catch(e) { value=undefined; }
    let diag=null;
    if(scope!=="wf" && path.startsWith("horizons.")) {
      const hd=selectedHD();
      const prefix="horizons."+state.horizon+".";
      const fieldPath=path.startsWith(prefix)?path.slice(prefix.length):"";
      const statuses=(hd&&hd.field_status)||{};
      const exact=statuses[fieldPath];
      const parent=Object.keys(statuses).filter(k=>fieldPath.startsWith(k+".")).sort((a,b)=>b.length-a.length)[0];
      diag=exact||statuses[parent]||null;
    }
    const endpoint=scope==="wf"?"/api/prediction/walkforward/report":"/api/prediction/decision/center";
    openModal("数字来源与解释",'<p class="plain">该数值由后端字段直接提供，浏览器未重新计算。</p>'+
      '<div class="ux-source-path">GET '+esc(endpoint)+'<br>'+esc(path)+'</div>'+
      (diag?'<h4>字段状态与缺失原因</h4><p class="plain">'+esc(diag.message_zh||"")+'</p>'+
        '<p class="detail">'+esc(blockerEvidence(diag))+'</p><pre>'+esc(JSON.stringify(diag,null,2))+'</pre>':"")+
      '<h4>后端实际值</h4><pre>'+esc(JSON.stringify(value===undefined?{status:"NOT_AVAILABLE"}:value,null,2))+'</pre>'+
      '<p class="detail">若字段为 null，普通模式显示阻断/证据不足，而不是填入默认数字。原始输入、公式和 trace 可在专业分析模式查看。</p>');
  }
  function openModal(title,body) { $("uxModalTitle").textContent=title; $("uxModalBody").innerHTML=body; $("uxModal").hidden=false; }
  function renderGlossaryList() {
    const q=($("uxGlossarySearch").value||"").trim().toLowerCase();
    const entries=Object.entries(DICT).filter(([k,d])=>!q||(k+d.name+d.plain+d.detail).toLowerCase().includes(q));
    $("uxGlossaryList").innerHTML=entries.map(([k,d])=>'<div class="ux-glossary-item"><b>'+esc(d.name)+'</b><p>'+esc(d.plain)+'</p></div>').join("")||'<p>没有匹配术语。</p>';
  }

  document.addEventListener("click",function(ev){
    const tb=ev.target.closest("[data-term]");
    if(tb) { ev.preventDefault(); openTerm(tb.dataset.term); return; }
    const sb=ev.target.closest("[data-source]");
    if(sb) { ev.preventDefault(); openSource(sb.dataset.source,sb.dataset.scope); }
  });
  document.addEventListener("keydown",e=>{if(e.key==="Escape") UX.closeModal();});
  window.addEventListener("resize",()=>{
    ["uxHistoryChart","uxDistributionChart","uxValidationChart","uxAccuracyChart"].forEach(id=>{const el=$(id);if(el&&el._uxChart){try{el._uxChart.resize();}catch(e){}}});
  });
  document.addEventListener("DOMContentLoaded",function(){
    let saved="simple"; try{saved=localStorage.getItem("quant_ux_mode")||"simple";}catch(e){}
    UX.setMode(saved); renderGlossaryList(); loadAvailableDates();
    setTimeout(()=>UX.analyze(),250);
  });
})();