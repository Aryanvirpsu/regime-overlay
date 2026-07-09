"""After-tax / after-cost simulation for the market-timing model vs buy&hold, from Rs 30,000.
Sequential trade simulation with per-year capital-gains tax settlement.

ASSUMPTIONS (stated, current-rate approximation):
  - round-trip trading cost: 0.15% of capital per trade (ETF brokerage + STT + slippage)
  - Short-Term Cap Gains (hold <365d): 15%   (note: raised to 20% post-Jul-2024)
  - Long-Term  Cap Gains (hold >=365d): 12.5%
  - short/long gains and losses NETTED within each calendar year (positive net taxed)
  - cash (37% of the time) earns 0%  <-- CONSERVATIVE vs the model (real: park in liquid fund ~6%)
  - benchmark: buy once, hold, one LTCG 12.5% on total gain at the end
    (NOTE: pre-2018 equity LTCG was 0% -> this OVERSTATES benchmark tax, i.e. flatters the model)
"""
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
r100 = regime_series(idx.Close, s100, s100); r200 = regime_series(idx.Close, s200, s200)
flips = r100.ne(r100.shift()).rolling(90).sum()
final = r100.where(~((flips >= 9) & (idx.Close < s200)), r200)

ret = idx.Close.pct_change().loc["2000-01-01":]
inv = final.reindex(ret.index, method="ffill").shift(1).fillna(True).astype(bool)

# extract trades (invested ride blocks) with entry+exit dates
block = (inv != inv.shift()).cumsum()
trades = []
for _, g in ret.groupby(block):
    if inv.loc[g.index[0]]:
        trades.append((g.index[0], g.index[-1], (g.index[-1]-g.index[0]).days, (1+g).prod()-1))
trades.sort()

INIT, COST, STCG, LTCG = 30000.0, 0.0015, 0.15, 0.125

def sim(cost, stcg, ltcg, cash_rate=0.0):
    cap = INIT; yr = None; st = lt = 0.0; prev_exit = ret.index[0]
    for entry, exit_dt, hold, r in trades:
        cap *= (1+cash_rate)**(max(0, (entry-prev_exit).days)/365)   # cash earns while flat
        y = exit_dt.year
        if yr is None: yr = y
        if y != yr:
            cap -= stcg*max(0, st) + ltcg*max(0, lt); st = lt = 0.0; yr = y
        c = cap*cost; gain = cap*r; cap += gain - c
        if hold < 365: st += gain - c
        else:          lt += gain - c
        prev_exit = exit_dt
    cap *= (1+cash_rate)**(max(0, (ret.index[-1]-prev_exit).days)/365)
    cap -= stcg*max(0, st) + ltcg*max(0, lt)
    return cap

model_gross = INIT*((1+ret*inv.astype(float)).prod())
model_net   = sim(COST, STCG, LTCG)
model_net20 = sim(COST, 0.20, LTCG)              # post-2024 STCG 20%
model_cash  = sim(COST, STCG, LTCG, 0.04)        # + cash parked in liquid fund (~4% net)
bench_gross = INIT*((1+ret).prod())
bench_net   = bench_gross - LTCG*(bench_gross - INIT)

def show(lab, v): print(f"  {lab:32s} Rs {v:>12,.0f}   ({v/INIT:.1f}x)")
print(f"\nStarting: Rs {INIT:,.0f}   |   {ret.index[0].date()} -> {ret.index[-1].date()}   ({len(trades)} trades)")
print("\nMODEL (market timing):")
show("gross (no cost/tax)", model_gross)
show("net: cost + 15% STCG, cash idle", model_net)
show("net: cost + 20% STCG, cash idle", model_net20)
show("net: cost + 15% STCG, cash @4%", model_cash)
print("\nBENCHMARK (buy & hold):")
show("gross", bench_gross)
show("net of 12.5% LTCG (overstated*)", bench_net)
print("\n* real benchmark tax is LOWER (pre-2018 LTCG exempt), so its net is likely HIGHER still.")
