"""MARKET-REGIME SWITCH, tested on bear-inclusive data (2018-2022: 2018 correction,
2020 COVID crash, 2022 selloff).
Signal: Nifty (^NSEI) vs its own 200-SMA. Ride-mode (hold) when Nifty>200SMA,
Protect-mode (cash) when Nifty<200SMA. Applied as an equal-weight portfolio overlay.
Compares RAW buy&hold vs REGIME-SWITCH on portfolio Sharpe + max drawdown."""
import numpy as np, pandas as pd
from trend_model import fetch

WARM, START, END = "2017-01-01", "2018-01-01", "2023-01-01"

BASKET = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","ITC.NS",
          "LT.NS","MARUTI.NS","SUNPHARMA.NS","TITAN.NS","AXISBANK.NS","KOTAKBANK.NS",
          "HINDUNILVR.NS","BAJFINANCE.NS","HCLTECH.NS","WIPRO.NS","NTPC.NS","ONGC.NS",
          "POWERGRID.NS","TATASTEEL.NS","JSWSTEEL.NS","HINDALCO.NS","ASIANPAINT.NS",
          "NESTLEIND.NS","BRITANNIA.NS","DRREDDY.NS","GRASIM.NS","EICHERMOT.NS","BHARTIARTL.NS"]

# --- Nifty regime lines ---
nifty = fetch("^NSEI", start=WARM, end=END)
for w in (50, 100, 200):
    nifty[f"sma{w}"] = nifty.Close.rolling(w).mean()

def regime_series(close, exit_line, reenter_line):
    """Stateful: exit when close<exit_line, re-enter when close>reenter_line (asymmetric ok)."""
    inv = True; out = []
    for c, xl, rl in zip(close.values, exit_line.values, reenter_line.values):
        if inv and not np.isnan(xl) and c < xl:   inv = False
        elif not inv and not np.isnan(rl) and c > rl: inv = True
        out.append(inv)
    return pd.Series(out, index=close.index)

REGIMES = {
    "reg 200/200":       regime_series(nifty.Close, nifty.sma200, nifty.sma200),
    "reg 100/100":       regime_series(nifty.Close, nifty.sma100, nifty.sma100),
    "reg exit200/re-50": regime_series(nifty.Close, nifty.sma200, nifty.sma50),
    "reg exit200/re100": regime_series(nifty.Close, nifty.sma200, nifty.sma100),
}
regime = REGIMES["reg 200/200"]                 # (kept for the bear-stretch printout below)

# --- stock prices -> returns matrix ---
prices = {}
for tk in BASKET:
    try:
        prices[tk] = fetch(tk, start=WARM, end=END).Close
    except Exception as e:
        print(f"  {tk} skip ({e})")
P = pd.DataFrame(prices).loc[START:END]
R = P.pct_change()

reg = regime.reindex(R.index, method="ffill").shift(1).fillna(False).astype(bool)  # yesterday's regime, no lookahead
raw_daily = R.mean(axis=1)

def metrics(daily):
    daily = daily.dropna()
    eq = (1 + daily).cumprod()
    total = eq.iloc[-1] - 1
    ann = eq.iloc[-1] ** (252 / len(daily)) - 1
    vol = daily.std() * np.sqrt(252)
    sharpe = ann / vol if vol > 0 else float("nan")
    mdd = (eq / eq.cummax() - 1).min()
    return total, ann, vol, sharpe, mdd

print(f"\nBasket: {P.shape[1]} stocks, {len(R)} days ({R.index[0].date()} -> {R.index[-1].date()})")
pct_bull = reg.mean()
print(f"Nifty regime: {pct_bull:.0%} of days RIDE (bull), {1-pct_bull:.0%} PROTECT (bear/cash)")
# show the protect (bear) stretches
b = reg.astype(bool); switch = b.ne(b.shift())
print("Bear (cash) stretches detected:")
starts = R.index[(~b) & switch]; ends = R.index[b & switch]
segs = []
cur = None
for d, on in zip(R.index, b):
    if not on and cur is None: cur = d
    if on and cur is not None: segs.append((cur, prevd)); cur = None
    prevd = d
if cur is not None: segs.append((cur, R.index[-1]))
for s, e in segs:
    if (e - s).days > 20: print(f"   {s.date()} -> {e.date()}  ({(e-s).days}d)")

print(f"\n{'strategy':18s} {'total':>9} {'ann':>7} {'vol':>7} {'Sharpe':>7} {'maxDD':>8}")
t, a, v, s, m = metrics(raw_daily)
print(f"{'RAW buy&hold':18s} {t:+8.1%} {a:+6.1%} {v:6.1%} {s:+6.2f} {m:+7.1%}")
for name, rseries in REGIMES.items():
    rf = rseries.reindex(R.index, method="ffill").shift(1).fillna(False).astype(float)
    d = R.mul(rf, axis=0).mean(axis=1)
    t, a, v, s, m = metrics(d)
    print(f"{name:18s} {t:+8.1%} {a:+6.1%} {v:6.1%} {s:+6.2f} {m:+7.1%}")
