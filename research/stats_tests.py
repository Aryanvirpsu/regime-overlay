"""Statistical inference for the regime overlay (fixed SMA-100, Sensex 2000-2026).
  TEST 1  Block-bootstrap 95% CI on the Sharpe DIFFERENCE (strategy - buy&hold).
  TEST 2  Random-timing null: does the ACTUAL timing beat random in/out sequences with the
          SAME exposure and SAME segment-length distribution? (isolates timing information)
  TEST 3  Deflated Sharpe Ratio (Bailey & Lopez de Prado): does the Sharpe survive the number
          of parameter trials + non-normal returns?
"""
import numpy as np, pandas as pd
from scipy.stats import norm
from trend_model import fetch
rng = np.random.default_rng(42)

def regime_series(close, xl, rl):
    inv = True; out = []
    for c, a, b in zip(close.values, xl.values, rl.values):
        if inv and not np.isnan(a) and c < a:   inv = False
        elif not inv and not np.isnan(b) and c > b: inv = True
        out.append(inv)
    return pd.Series(out, index=close.index)

def sharpe_ann(x): x = x.dropna(); return x.mean()/x.std()*np.sqrt(252)

idx = fetch("^BSESN", start="1998-06-01")
close = idx.Close; s200 = close.rolling(200).mean(); r200 = regime_series(close, s200, s200)

def model_positions(n):
    sn = close.rolling(n).mean(); rn = regime_series(close, sn, sn)
    flips = rn.ne(rn.shift()).rolling(90).sum()
    final = rn.where(~((flips >= 9) & (close < s200)), r200)
    return final.shift(1)

ret = close.pct_change().loc["2000-01-01":]
pos = model_positions(100).reindex(ret.index).fillna(True).astype(float)
strat = ret * pos
bench = ret.copy()
T = len(ret)

print(f"\nSTATISTICAL TESTS | fixed SMA-100 | Sensex {ret.index[0].date()}->{ret.index[-1].date()} (T={T})")
print(f"Sharpe: strategy {sharpe_ann(strat):.2f} | buy&hold {sharpe_ann(bench):.2f} | "
      f"diff {sharpe_ann(strat)-sharpe_ann(bench):+.2f}")

# ---------- TEST 1: circular block bootstrap on Sharpe difference ----------
L, NB = 21, 5000                                    # ~1-month blocks
S = np.column_stack([strat.values, bench.values]); n = len(S)
nb = int(np.ceil(n / L))
diffs = np.empty(NB)
for b in range(NB):
    starts = rng.integers(0, n, nb)
    rows = (starts[:, None] + np.arange(L)) % n
    samp = S[rows.ravel()[:n]]
    ss = samp[:, 0].mean()/samp[:, 0].std(); bb = samp[:, 1].mean()/samp[:, 1].std()
    diffs[b] = (ss - bb) * np.sqrt(252)
lo, hi = np.percentile(diffs, [2.5, 97.5]); p1 = np.mean(diffs <= 0)
print(f"\n[1] Bootstrap dSharpe: mean {diffs.mean():+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}], "
      f"p(dSharpe<=0)={p1:.4f}  -> {'SIGNIFICANT' if hi<0 or lo>0 else 'n.s.'}")

# ---------- TEST 2: random-timing null (shuffle ride/cash segment lengths) ----------
pb = pos.values.astype(bool)
segs, cur, cnt = [], pb[0], 1
for v in pb[1:]:
    if v == cur: cnt += 1
    else: segs.append((cur, cnt)); cur, cnt = v, 1
segs.append((cur, cnt))
ride = [c for s, c in segs if s]; cash = [c for s, c in segs if not s]
states = [s for s, c in segs]                       # alternation pattern
actual = sharpe_ann(strat); NP = 5000; null = np.empty(NP)
rv = ret.values
for k in range(NP):
    r2 = rng.permutation(ride).tolist(); c2 = rng.permutation(cash).tolist()
    seq = []
    for s in states: seq.append((s, r2.pop() if s else c2.pop()))
    p = np.concatenate([np.full(c, s, float) for s, c in seq])[:n]
    x = rv * p; m, sd = np.nanmean(x), np.nanstd(x)
    null[k] = m/sd*np.sqrt(252)
p2 = np.mean(null >= actual)
print(f"[2] Random-timing null: actual Sharpe {actual:.2f} vs random mean {null.mean():.2f} "
      f"(95th pct {np.percentile(null,95):.2f}), p={p2:.4f}  "
      f"-> timing {'ADDS info' if p2<0.05 else 'NOT distinguishable'}")

# ---------- TEST 3: Deflated Sharpe Ratio ----------
GRID = [50, 75, 90, 95, 100, 105, 110, 125, 150, 175, 200]
trial_sr = []
for g in GRID:
    pg = model_positions(g).reindex(ret.index).fillna(True).astype(float)
    xg = (ret*pg).dropna(); trial_sr.append(xg.mean()/xg.std())     # daily (per-obs) SR
sr = strat.dropna().mean()/strat.dropna().std()                     # daily SR of chosen config
r = strat.dropna(); g1 = ((r-r.mean())**3).mean()/r.std()**3; g2 = ((r-r.mean())**4).mean()/r.std()**4
N = len(GRID); gamma = 0.5772156649; e = np.e
V = np.var(trial_sr, ddof=1)
sr0 = np.sqrt(V) * ((1-gamma)*norm.ppf(1-1/N) + gamma*norm.ppf(1-1/(N*e)))
dsr = norm.cdf(((sr - sr0)*np.sqrt(T-1)) / np.sqrt(1 - g1*sr + (g2-1)/4*sr**2))
print(f"[3] Deflated Sharpe: {N} trials, expected-max SR0(daily) {sr0:.3f}, observed {sr:.3f}, "
      f"skew {g1:+.2f}, kurt {g2:.1f}")
print(f"    DSR = {dsr:.4f}  -> {'SURVIVES deflation (>0.95)' if dsr>0.95 else 'does NOT survive'}")
