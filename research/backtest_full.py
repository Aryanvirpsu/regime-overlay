"""Full 2000-2026 backtest of the market-timing model, complete metric suite.
Instrument + signal = Sensex (^BSESN, data from 1998 -> covers 2000 dotcom, 2008 GFC, 2020 COVID).
Model: 100-SMA primary + dormant 200-SMA grind fallback. Benchmark = buy&hold the index.
Note: 100-SMA was tuned on Nifty; Sensex/Nifty ~0.98 corr so it transfers (not re-tuned for Sensex)."""
import numpy as np, pandas as pd
from trend_model import fetch

def regime_series(close, xl, rl):
    inv = True; out = []
    for c, a, b in zip(close.values, xl.values, rl.values):
        if inv and not np.isnan(a) and c < a:   inv = False
        elif not inv and not np.isnan(b) and c > b: inv = True
        out.append(inv)
    return pd.Series(out, index=close.index)

idx = fetch("^BSESN", start="1998-06-01")
s100 = idx.Close.rolling(100).mean(); s200 = idx.Close.rolling(200).mean()
r100 = regime_series(idx.Close, s100, s100)
r200 = regime_series(idx.Close, s200, s200)
flips = r100.ne(r100.shift()).rolling(90).sum()
use200 = (flips >= 9) & (idx.Close < s200)
final = r100.where(~use200, r200)

START = "2000-01-01"
ret = idx.Close.pct_change().loc[START:]
inv = final.reindex(ret.index, method="ffill").shift(1).fillna(True).astype(bool)
strat = ret * inv.astype(float)
years = len(ret) / 252

def stats(daily):
    daily = daily.dropna(); eq = (1+daily).cumprod()
    cagr = eq.iloc[-1] ** (252/len(daily)) - 1
    mdd = (eq/eq.cummax() - 1).min()
    sharpe = daily.mean()/daily.std()*np.sqrt(252)
    dd = np.sqrt((np.minimum(daily, 0)**2).mean())
    sortino = daily.mean()/dd*np.sqrt(252) if dd > 0 else np.nan
    calmar = cagr/abs(mdd) if mdd < 0 else np.nan
    return cagr, mdd, sharpe, sortino, calmar

sc, sm, ss, sso, scal = stats(strat)
bc, bm, bs, bso, bcal = stats(ret)

# trades = continuous invested (RIDE) blocks
block = (inv != inv.shift()).cumsum()
tr_rets, tr_lens = [], []
for _, g in ret.groupby(block):
    if inv.loc[g.index[0]]:
        tr_rets.append((1+g).prod()-1); tr_lens.append(len(g))
tr_rets = np.array(tr_rets)
win = (tr_rets > 0).mean(); ntr = len(tr_rets)
avg_tr = tr_rets.mean(); avg_len = np.mean(tr_lens)
time_inv = inv.mean(); time_cash = 1 - time_inv

print(f"\n{'='*58}")
print(f"MARKET-TIMING MODEL  |  Sensex  |  {ret.index[0].date()} -> {ret.index[-1].date()}  ({years:.1f} yrs)")
print(f"{'='*58}")
print(f"{'METRIC':26s} {'MODEL':>12} {'BENCHMARK':>12}")
print(f"{'-'*58}")
print(f"{'CAGR':26s} {sc:>11.1%} {bc:>11.1%}")
print(f"{'Max Drawdown':26s} {sm:>11.1%} {bm:>11.1%}")
print(f"{'Sharpe Ratio':26s} {ss:>11.2f} {bs:>11.2f}")
print(f"{'Sortino Ratio':26s} {sso:>11.2f} {bso:>11.2f}")
print(f"{'Calmar Ratio':26s} {scal:>11.2f} {bcal:>11.2f}")
print(f"{'-'*58}")
print(f"{'Win %':26s} {win:>11.1%}")
print(f"{'Number of Trades':26s} {ntr:>11d}")
print(f"{'Average Trade':26s} {avg_tr:>11.1%}")
print(f"{'Avg Time Invested/trade':26s} {avg_len:>8.0f} d ({avg_len/252*12:.1f} mo)")
print(f"{'Time Invested':26s} {time_inv:>11.1%}")
print(f"{'Time in Cash':26s} {time_cash:>11.1%}")
print(f"{'='*58}")

# also total return + a sense of the ride
eqs = (1+strat.dropna()).cumprod().iloc[-1]-1; eqb = (1+ret.dropna()).cumprod().iloc[-1]-1
print(f"Total return: model {eqs:+.0%}  vs  benchmark {eqb:+.0%}")
