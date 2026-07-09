"""FORWARD / PAPER TEST: run the FINAL India config on 2023-01 -> now.
This data was NOT used to choose any parameter (config tuned on 2008 + 2018-22), so it's a
genuine out-of-sample check. Expect: bull-heavy period, so the switch's crash-protection edge
mostly can't show; the honest questions are (a) how much does it drag vs raw, (b) did it handle
the late-2024/early-2025 correction sensibly."""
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
    return eq.iloc[-1]-1, ann, ann/vol if vol > 0 else np.nan, (eq/eq.cummax()-1).min()

INDIA = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","ITC.NS",
         "LT.NS","MARUTI.NS","SUNPHARMA.NS","AXISBANK.NS","HINDUNILVR.NS","WIPRO.NS",
         "HCLTECH.NS","NTPC.NS","ONGC.NS","TATASTEEL.NS","HINDALCO.NS","DRREDDY.NS",
         "GRASIM.NS","BHARTIARTL.NS","KOTAKBANK.NS","ASIANPAINT.NS","TITAN.NS","CIPLA.NS"]
WARM, START = "2022-01-01", "2023-01-01"      # end = today

idx = fetch("^NSEI", start=WARM)
idx["s100"] = idx.Close.rolling(100).mean(); idx["s200"] = idx.Close.rolling(200).mean()
r100 = regime_series(idx.Close, idx.s100, idx.s100)
r200 = regime_series(idx.Close, idx.s200, idx.s200)
flips = r100.ne(r100.shift()).rolling(90).sum()
use200 = (flips >= 9) & (idx.Close < idx.s200)
final = r100.where(~use200, r200)              # FINAL config

prices = {}
for tk in INDIA:
    try:
        s = fetch(tk, start=WARM).Close
        if s.loc[START:].notna().sum() > 200: prices[tk] = s
    except Exception: pass
R = pd.DataFrame(prices).loc[START:].pct_change()
def strat(reg):
    rf = reg.reindex(R.index, method="ffill").shift(1).fillna(False).astype(float)
    return R.mul(rf, axis=0).mean(axis=1)

r100_al = r100.reindex(R.index, method="ffill").shift(1).fillna(True).astype(bool)
print(f"\nFORWARD TEST  {R.index[0].date()} -> {R.index[-1].date()}  ({R.shape[1]} stocks, {len(R)} days)")
print(f"100-SMA regime: in-market {r100_al.mean():.0%} of days, cash {1-r100_al.mean():.0%}")
cur = None; prevd = R.index[0]
print("Cash (protect) stretches (>15d):")
any_bear = False
for d, on in zip(R.index, r100_al):
    if not on and cur is None: cur = d
    if on and cur is not None:
        if (prevd-cur).days > 15: print(f"   {cur.date()} -> {prevd.date()}  ({(prevd-cur).days}d)"); any_bear = True
        cur = None
    prevd = d
if cur is not None and (R.index[-1]-cur).days > 15: print(f"   {cur.date()} -> {R.index[-1].date()} (open)"); any_bear = True
if not any_bear: print("   (none >15d - basically a continuous bull, switch stayed invested)")

print(f"\n{'strategy':22s} {'total':>9} {'ann':>7} {'Sharpe':>7} {'maxDD':>8}")
for lab, d in [("raw buy&hold", R.mean(axis=1)), ("PLAIN 100-SMA", strat(r100)),
               ("FINAL (100+dorm200)", strat(final))]:
    t, a, s, m = metrics(d)
    print(f"{lab:22s} {t:+8.1%} {a:+6.1%} {s:+6.2f} {m:+7.1%}")
