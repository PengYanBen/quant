import time, sys, math
sys.path.insert(0, "/root/workspace/stock-analyzer")
import requests, pandas as pd
from app import cache, em_client, services

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
     "Referer": "https://quote.eastmoney.com/"}
FS = "m:0 t:6,m:0 t:80,m:1 t:2,m:1 t:23,m:0 t:81 s:2048"
log = open("/root/log/seed2.log", "a", buffering=1)
def L(m): print(time.strftime("%H:%M:%S"), m, file=log)

def fetch_page(pn, pz=100, tries=3):
    p = {"pn": pn, "pz": pz, "po": 1, "np": 1, "fltt": 2, "invt": 2, "fid": "f3",
         "fs": FS, "fields": ",".join(em_client._SPOT_FIELDS.keys())}
    for a in range(tries):
        try:
            r = requests.get("https://push2.eastmoney.com/api/qt/clist/get", params=p, headers=H, timeout=12)
            js = r.json(); d = js.get("data") or {}
            diff = d.get("diff") or []
            if isinstance(diff, dict): diff = list(diff.values())
            return d.get("total"), diff
        except Exception:
            time.sleep(2 * (a + 1))
    return None, []

L("=== spot pagination start ===")
all_rows = []; total = None; consec_fail = 0
for pn in range(1, 70):
    t, diff = fetch_page(pn)
    if t: total = t
    if not diff:
        consec_fail += 1
        if consec_fail >= 3:
            L(f"stop at pn={pn} after consecutive fails"); break
        time.sleep(3); continue
    consec_fail = 0
    all_rows.extend(diff)
    if pn % 10 == 0 or (total and len(all_rows) >= total):
        df = pd.DataFrame(all_rows).rename(columns=em_client._SPOT_FIELDS)
        df = df[[c for c in em_client._SPOT_FIELDS.values() if c in df.columns]]
        for col in em_client._SPOT_NUM:
            if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce")
        cache.save_df("spot", df)
        L(f"pn={pn} total={total} saved={len(df)}")
    if total and len(all_rows) >= total:
        break
    time.sleep(0.5)
# final save
if all_rows:
    df = pd.DataFrame(all_rows).rename(columns=em_client._SPOT_FIELDS)
    df = df[[c for c in em_client._SPOT_FIELDS.values() if c in df.columns]]
    for col in em_client._SPOT_NUM:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce")
    cache.save_df("spot", df)
    L(f"SPOT DONE saved={len(df)} (total={total})")

L("=== universe klines start ===")
ok = fail = 0
for code in services.UNIVERSE_CODES:
    tbl = f"kline_{code}_daily_qfq"
    cur = cache.load_df(tbl)
    if cur is not None and len(cur) > 200:
        ok += 1; continue
    done = False
    for attempt in range(3):
        try:
            k = em_client.kline(code)
            if k is not None and len(k):
                cache.save_df(tbl, k); ok += 1; done = True; break
        except Exception:
            time.sleep(4 * (attempt + 1))
    if not done: fail += 1; L(f"kline {code} FAIL")
    time.sleep(1.0)
L(f"KLINE DONE ok={ok} fail={fail}")
