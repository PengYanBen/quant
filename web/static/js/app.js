// Shared helpers for InStock frontend
const API_BASE = "";

async function api(path){
  const r = await fetch(API_BASE + path);
  if(!r.ok) throw new Error("HTTP "+r.status);
  return await r.json();
}
async function post(path, body){
  const r = await fetch(API_BASE + path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body||{})});
  return await r.json();
}
function toast(msg){
  const t = document.getElementById("toast"); if(!t) return alert(msg);
  t.textContent = msg; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(()=>t.classList.remove("show"), 2800);
}
function fmt(v, nd=2){
  if(v===null||v===undefined||v===""||Number.isNaN(v)) return "-";
  if(typeof v==="number"){ return v.toLocaleString("zh-CN",{maximumFractionDigits:nd, minimumFractionDigits:0}); }
  return v;
}
function pct(v){ if(v===null||v===undefined||Number.isNaN(v)) return "-";
  const s = (v>0?"+":"") + Number(v).toFixed(2) + "%"; return s; }
function cls(v){ if(v===null||v===undefined) return "muted"; return v>0?"up":(v<0?"down":"muted"); }
function colorNum(v){ return v>0? '#ef4444' : (v<0? '#22c55e' : '#8b97a8'); }
function yi(v){ if(v===null||v===undefined||Number.isNaN(v)) return "-"; return (v/1e8).toFixed(2)+"亿"; }
function esc(s){ return String(s==null?"":s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

// global search -> jump to kline page
document.addEventListener("DOMContentLoaded", ()=>{
  const inp = document.getElementById("globalSearch");
  if(inp){
    inp.addEventListener("keydown", async (e)=>{
      if(e.key!=="Enter") return;
      const q = inp.value.trim(); if(!q) return;
      try{
        const res = await api("/api/search?q="+encodeURIComponent(q));
        if(res.rows && res.rows.length){
          const code = res.rows[0].code;
          if(res.rows.length>1){
            // show quick picker
            showSearchResults(res.rows);
          }else{
            location.href = "/kline?code="+code;
          }
        }else toast("未找到匹配股票");
      }catch(err){ toast("搜索失败: "+err.message); }
    });
  }
});
function showSearchResults(rows){
  let html = '<div class="card" style="margin-top:12px"><h3>匹配结果（点击进入）</h3><div class="table-wrap"><table><thead><tr><th>代码</th><th>名称</th><th>现价</th><th>涨跌幅</th></tr></thead><tbody>';
  rows.forEach(r=>{ html += `<tr style="cursor:pointer" onclick="location.href='/kline?code=${r.code}'"><td>${r.code}</td><td>${esc(r.name)}</td><td>${fmt(r.price)}</td><td class="${cls(r.pct_chg)}">${pct(r.pct_chg)}</td></tr>`; });
  html += '</tbody></table></div></div>';
  const c = document.querySelector(".content");
  const old = document.getElementById("searchResults"); if(old) old.remove();
  const div = document.createElement("div"); div.id="searchResults"; div.innerHTML=html; c.prepend(div);
}

// ECharts theme defaults
const CHART_BG = "transparent";
const AXIS_STYLE = {axisLine:{lineStyle:{color:"#2a3142"}}, axisLabel:{color:"#8b97a8"}, splitLine:{lineStyle:{color:"#1c2333"}}};
function baseGrid(){ return {left:52, right:18, top:18, bottom:26}; }
