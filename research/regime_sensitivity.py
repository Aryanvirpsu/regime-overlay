"""SMA sensitivity (robustness) for the regime overlay on BSE Sensex, 2000-2026.
Vary the PRIMARY SMA look-back (90/95/100/105/110); dormant SMA-200 fallback held fixed.
Reports CAGR, Sharpe, MaxDD -> shows whether SMA-100 is a lucky peak or a stable plateau."""
import numpy as np, pandas as pd
from trend_model import fetch

def regime_series(close, xl, rl):
    inv = True; out = []
    for c, a, b in zip(close.values, xl.values, rl.values):
        if inv and not np.isnan(a) and c < a:   inv = False
        elif not inv and not np.isnan(b) and c > b: inv = True
        out.append(inv)
    return pd.Series(out, index=close.index)

def stats(daily):
    daily = daily.dropna(); eq = (1+daily).cumprod()
    cagr = eq.iloc[-1]**(252/len(daily))-1
    mdd = (eq/eq.cummax()-1).min()
    sharpe = daily.mean()/daily.std()*np.sqrt(252)
    return cagr, sharpe, mdd

idx = fetch("^BSESN", start="1998-06-01")
s200 = idx.Close.rolling(200).mean()
r200 = regime_series(idx.Close, s200, s200)
ret = idx.Close.pct_change().loc["2000-01-01":]

print(f"\nSMA SENSITIVITY  |  Sensex  |  {ret.index[0].date()} -> {ret.index[-1].date()}")
print(f"{'primary SMA':12s} {'CAGR':>8} {'Sharpe':>8} {'MaxDD':>8}")
bc, bs, bm = stats(ret)
print(f"{'buy&hold':12s} {bc:>7.1%} {bs:>7.2f} {bm:>7.1%}")
print("-"*40)
for n in [90, 95, 100, 105, 110]:
    sn = idx.Close.rolling(n).mean()
    rn = regime_series(idx.Close, sn, sn)
    flips = rn.ne(rn.shift()).rolling(90).sum()
    final = rn.where(~((flips >= 9) & (idx.Close < s200)), r200)
    inv = final.reindex(ret.index, method="ffill").shift(1).fillna(True).astype(float)
    c, s, m = stats(ret*inv)
    print(f"SMA-{n:<8d} {c:>7.1%} {s:>7.2f} {m:>7.1%}")
