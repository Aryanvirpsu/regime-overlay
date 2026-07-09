"""INDIA FINAL config: plain 100-SMA primary + ultra-dormant 200-SMA fallback.
Dormancy upgrade: 200 takes over ONLY when BOTH (a) 100 is whipsawing (>=thr flips/window)
AND (b) price is below the 200-SMA (a genuine sustained grind, NOT a V-recovery).
Condition (b) is what keeps it asleep during India's recoveries where it used to clip gains.
Tested on both Indian crashes (2008 grind + 2020 V)."""
import numpy as np, pandas as pd
from trend_model import fetch

def regime_series(close, xl, rl):
    inv = True; out = []
    for c, a, b in zip(close.values, xl.values, rl.values):
        if inv and not np.isnan(a) and c < a:   inv = False
        elif not inv and not np.isnan(b) and c > b: inv = True
        out.append(inv)
    return pd.Series(out, index=close.index)

def metrics(daily):
    daily = daily.dropna(); eq = (1 + daily).cumprod()
    ann = eq.iloc[-1] ** (252 / len(daily)) - 1
    vol = daily.std() * np.sqrt(252)
    return eq.iloc[-1]-1, ann/vol if vol > 0 else np.nan, (eq/eq.cummax()-1).min()

INDIA = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","ITC.NS",
         "LT.NS","MARUTI.NS","SUNPHARMA.NS","AXISBANK.NS","HINDUNILVR.NS","WIPRO.NS",
         "HCLTECH.NS","NTPC.NS","ONGC.NS","TATASTEEL.NS","HINDALCO.NS","DRREDDY.NS",
         "GRASIM.NS","BHARTIARTL.NS","KOTAKBANK.NS","ASIANPAINT.NS","TITAN.NS","CIPLA.NS"]

def run(warm, start, end, label):
    idx = fetch("^NSEI", start=warm, end=end)
    idx["s100"] = idx.Close.rolling(100).mean(); idx["s200"] = idx.Close.rolling(200).mean()
    r100 = regime_series(idx.Close, idx.s100, idx.s100)
    r200 = regime_series(idx.Close, idx.s200, idx.s200)
    flips = r100.ne(r100.shift()).rolling(90).sum()
    below200 = idx.Close < idx.s200

    prices = {}
    for tk in INDIA:
        try:
            s = fetch(tk, start=warm, end=end).Close
            if s.loc[start:end].notna().sum() > 800: prices[tk] = s
        except Exception: pass
    R = pd.DataFrame(prices).loc[start:end].pct_change()
    def strat(reg):
        rf = reg.reindex(R.index, method="ffill").shift(1).fillna(False).astype(float)
        return R.mul(rf, axis=0).mean(axis=1)

    print(f"\n=== {label}  ({R.shape[1]} stocks) ===")
    print(f"{'strategy':22s} {'total':>9} {'Sharpe':>7} {'maxDD':>8} {'200act':>7}")
    for lab, d in [("raw", R.mean(axis=1)), ("PLAIN 100 (primary)", strat(r100)),
                   ("reg200", strat(r200))]:
        t, s, m = metrics(d); print(f"{lab:22s} {t:+8.1%} {s:+6.2f} {m:+7.1%} {'-':>7}")
    # dormant-200 with the AND-below-200 grind filter, a few thresholds
    for thr in [5, 7, 9]:
        use200 = (flips >= thr) & below200
        hyb = r100.where(~use200, r200)
        t, s, m = metrics(strat(hyb)); act = use200.reindex(R.index).mean()
        print(f"{'100 + dormant200 t'+str(thr):22s} {t:+8.1%} {s:+6.2f} {m:+7.1%} {act:6.0%}")

run("2017-06-01", "2018-01-01", "2023-01-01", "INDIA 2018-2022 (COVID V)")
run("2007-01-01", "2008-01-01", "2014-01-01", "INDIA 2008-2013 (GFC grind)")
