"""WALK-FORWARD ANALYSIS of the regime overlay (BSE Sensex).

Protocol (no in-sample overlap, no look-ahead):
  - Parameter grid: primary SMA in {50,75,100,125,150,175,200}; dormant SMA-200 grind fallback fixed.
  - Rolling in-sample (IS) window = 5 years (1260 trading days).
  - Out-of-sample (OOS) window   = 1 year (252 trading days).
  - On each step: pick the SMA that MAXIMISES IS Sharpe, apply it to the NEXT (unseen) OOS year,
    record OOS daily returns, roll forward by one OOS window.
  - Stitch all OOS segments into one continuous OOS equity curve; report metrics on it.
Comparisons: buy&hold and fixed-SMA-100, both over the identical stitched OOS span.
"""
import numpy as np, pandas as pd
from trend_model import fetch

GRID = [50, 75, 100, 125, 150, 175, 200]
IS_LEN, OOS_LEN = 1260, 252

def regime_series(close, xl, rl):
    inv = True; out = []
    for c, a, b in zip(close.values, xl.values, rl.values):
        if inv and not np.isnan(a) and c < a:   inv = False
        elif not inv and not np.isnan(b) and c > b: inv = True
        out.append(inv)
    return pd.Series(out, index=close.index)

def metrics(daily):
    daily = daily.dropna(); eq = (1+daily).cumprod()
    cagr = eq.iloc[-1]**(252/len(daily))-1
    mdd = (eq/eq.cummax()-1).min()
    sh = daily.mean()/daily.std()*np.sqrt(252)
    dd = np.sqrt((np.minimum(daily,0)**2).mean())
    so = daily.mean()/dd*np.sqrt(252) if dd>0 else np.nan
    cal = cagr/abs(mdd) if mdd<0 else np.nan
    return cagr, mdd, sh, so, cal

idx = fetch("^BSESN", start="1998-06-01")
close = idx.Close
s200 = close.rolling(200).mean()
r200 = regime_series(close, s200, s200)
ret_full = close.pct_change()

# pre-compute the full daily strategy-return series for each grid SMA
strat = {}
for n in GRID:
    sn = close.rolling(n).mean()
    rn = regime_series(close, sn, sn)
    flips = rn.ne(rn.shift()).rolling(90).sum()
    final = rn.where(~((flips >= 9) & (close < s200)), r200)
    pos = final.shift(1).fillna(True).astype(float)          # one-day lag
    strat[n] = ret_full * pos

# align on rows where SMA-200 is defined
valid = ret_full.index[s200.notna()]
R = ret_full.loc[valid]
n_days = len(R)

# walk forward
oos_segments = []; picks = []
def sharpe(x):
    x = x.dropna(); return x.mean()/x.std()*np.sqrt(252) if len(x) > 30 and x.std() > 0 else -9

i = IS_LEN
while i + OOS_LEN <= n_days:
    is_idx = R.index[i-IS_LEN:i]
    oos_idx = R.index[i:i+OOS_LEN]
    best = max(GRID, key=lambda n: sharpe(strat[n].loc[is_idx]))
    oos_segments.append(strat[best].loc[oos_idx])
    picks.append((oos_idx[0], oos_idx[-1], best))
    i += OOS_LEN

wf = pd.concat(oos_segments)               # stitched OOS strategy returns
span = wf.index
bh = R.loc[span]                           # buy&hold over identical OOS span
fixed100 = strat[100].loc[span]            # fixed SMA-100 over identical span

print(f"\nWALK-FORWARD  |  Sensex  |  OOS span {span[0].date()} -> {span[-1].date()} ({len(wf)} days)")
print(f"IS=5y, OOS=1y, grid={GRID}, selection=IS Sharpe\n")
print("Selected SMA per OOS year:")
for a, b, n in picks: print(f"   {a.date()} -> {b.date()}:  SMA-{n}")
from collections import Counter
print("Selection frequency:", dict(Counter(n for *_, n in picks)))

print(f"\n{'strategy':22s} {'CAGR':>7} {'MaxDD':>8} {'Sharpe':>7} {'Sortino':>8} {'Calmar':>7}")
for lab, d in [("Walk-Forward (adaptive)", wf), ("Fixed SMA-100", fixed100), ("Buy & Hold", bh)]:
    c, m, sh, so, cal = metrics(d)
    print(f"{lab:22s} {c:>6.1%} {m:>7.1%} {sh:>7.2f} {so:>8.2f} {cal:>7.2f}")

print(f"\nTotal OOS return: WF {(1+wf).prod()-1:+.0%} | fixed-100 {(1+fixed100).prod()-1:+.0%} "
      f"| B&H {(1+bh).prod()-1:+.0%}")
