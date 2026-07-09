"""STRESS TEST the regime switch on 2008-2014 (GFC = slow grinding crash, different shape
from COVID's V). If 100-SMA only won by fitting COVID, it should fail here.
Same construction as regime_switch.py: Nifty vs its SMA, equal-weight portfolio, cash on bear."""
import numpy as np, pandas as pd
from trend_model import fetch

WARM, START, END = "2007-01-01", "2008-01-01", "2014-01-01"

BASKET = ["RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","ITC.NS",
          "LT.NS","MARUTI.NS","SUNPHARMA.NS","AXISBANK.NS","HINDUNILVR.NS","WIPRO.NS",
          "HCLTECH.NS","NTPC.NS","ONGC.NS","TATASTEEL.NS","HINDALCO.NS","DRREDDY.NS",
          "GRASIM.NS","BHARTIARTL.NS","KOTAKBANK.NS","ASIANPAINT.NS","NESTLEIND.NS",
          "TITAN.NS","CIPLA.NS","BPCL.NS","GAIL.NS","BEL.NS","TATAMOTORS.NS"]

nifty = fetch("^NSEI", start=WARM, end=END)
for w in (50, 100, 200):
    nifty[f"sma{w}"] = nifty.Close.rolling(w).mean()

def regime_series(close, exit_line, reenter_line):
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

prices = {}
for tk in BASKET:
    try:
        s = fetch(tk, start=WARM, end=END).Close
        if s.loc[START:END].notna().sum() > 800: prices[tk] = s
    except Exception as e:
        print(f"  {tk} skip ({e})")
P = pd.DataFrame(prices).loc[START:END]
R = P.pct_change()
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

reg200 = REGIMES["reg 200/200"].reindex(R.index, method="ffill").shift(1).fillna(False).astype(bool)
pct = reg200.mean()
print(f"\nBasket: {P.shape[1]} stocks, {len(R)} days ({R.index[0].date()} -> {R.index[-1].date()})")
print(f"Nifty 200-SMA regime: {pct:.0%} RIDE / {1-pct:.0%} PROTECT")
b = reg200; cur = None; prevd = R.index[0]
print("Bear (cash) stretches (>20d):")
for d, on in zip(R.index, b):
    if not on and cur is None: cur = d
    if on and cur is not None:
        if (prevd - cur).days > 20: print(f"   {cur.date()} -> {prevd.date()}  ({(prevd-cur).days}d)")
        cur = None
    prevd = d
if cur is not None and (R.index[-1]-cur).days > 20: print(f"   {cur.date()} -> {R.index[-1].date()}")

print(f"\n{'strategy':18s} {'total':>9} {'ann':>7} {'vol':>7} {'Sharpe':>7} {'maxDD':>8}")
t, a, v, s, m = metrics(raw_daily)
print(f"{'RAW buy&hold':18s} {t:+8.1%} {a:+6.1%} {v:6.1%} {s:+6.2f} {m:+7.1%}")
for name, rs in REGIMES.items():
    rf = rs.reindex(R.index, method="ffill").shift(1).fillna(False).astype(float)
    t, a, v, s, m = metrics(R.mul(rf, axis=0).mean(axis=1))
    print(f"{name:18s} {t:+8.1%} {a:+6.1%} {v:6.1%} {s:+6.2f} {m:+7.1%}")
