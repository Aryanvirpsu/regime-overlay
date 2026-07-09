"""
regime_overlay.py
=================
A simple, pre-committed **market-regime allocation overlay** for broad equity indices.

The rule
--------
Hold the index while it trades above its 100-day simple moving average (SMA-100); rotate to
cash when it trades below. A *dormant* SMA-200 fallback takes over only during sustained,
high-whipsaw declines (>=9 regime flips in the trailing 90 days AND price below the SMA-200),
which keeps the slow line asleep during sharp V-recoveries and awake only in true grinds.

Design goals
------------
- **No look-ahead:** the position on day t uses the regime state known at the close of t-1.
- **Pre-committed:** parameters are fixed a priori; walk-forward analysis shows annual
  re-optimization adds essentially no value over the fixed SMA-100.
- **Reactive, not predictive:** the overlay is a drawdown-reduction tool; it does not forecast.

See the accompanying white paper for full methodology, results, and limitations.
Author: Aryan Vir.  License: MIT.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def sma(series: pd.Series, n: int) -> pd.Series:
    """n-period simple moving average."""
    return series.rolling(n).mean()


# ---------------------------------------------------------------------------
# Regime construction (causal, stateful)
# ---------------------------------------------------------------------------
def _regime(close: pd.Series, exit_line: pd.Series, reenter_line: pd.Series) -> pd.Series:
    """Stateful regime with hysteresis: exit when close < exit_line, re-enter when
    close > reenter_line. Returns a boolean Series (True = RIDE/invested)."""
    invested, out = True, []
    for c, x, r in zip(close.to_numpy(), exit_line.to_numpy(), reenter_line.to_numpy()):
        if invested and not np.isnan(x) and c < x:
            invested = False
        elif not invested and not np.isnan(r) and c > r:
            invested = True
        out.append(invested)
    return pd.Series(out, index=close.index)


def build_regime(close: pd.Series, primary: int = 100, fallback: int = 200,
                 flip_window: int = 90, flip_thresh: int = 9) -> pd.Series:
    """Full model regime: primary SMA switch + grind-gated dormant fallback.

    Parameters
    ----------
    close : daily closing prices of the index (dividend/split adjusted).
    primary : primary SMA look-back (default 100; India-tuned).
    fallback : slower SMA look-back for the grind fallback (default 200).
    flip_window, flip_thresh : the fallback engages when the primary regime has flipped
        at least `flip_thresh` times over the trailing `flip_window` days AND price is
        below the fallback SMA.

    Returns
    -------
    Boolean Series (True = RIDE/invested, False = PROTECT/cash).
    """
    sp, sf = sma(close, primary), sma(close, fallback)
    r_primary = _regime(close, sp, sp)
    r_fallback = _regime(close, sf, sf)
    flips = r_primary.ne(r_primary.shift()).rolling(flip_window).sum()
    activate_fallback = (flips >= flip_thresh) & (close < sf)
    return r_primary.where(~activate_fallback, r_fallback)


def positions(regime: pd.Series) -> pd.Series:
    """Convert a regime Series into tradeable positions with a one-day lag (no look-ahead):
    the position on day t uses the regime state as of the close of t-1."""
    return regime.astype(float).shift(1).fillna(1.0)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def backtest(close: pd.Series, regime: pd.Series, cash_rate: float = 0.0) -> pd.Series:
    """Daily strategy returns: index return when invested, `cash_rate` (annual) when in cash."""
    r_index = close.pct_change()
    pos = positions(regime).reindex(r_index.index).fillna(1.0)
    r_cash = (1 + cash_rate) ** (1 / TRADING_DAYS) - 1
    return pos * r_index + (1 - pos) * r_cash


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------
def metrics(daily: pd.Series) -> dict:
    """Standard performance metrics from a daily-return series."""
    d = daily.dropna()
    eq = (1 + d).cumprod()
    cagr = eq.iloc[-1] ** (TRADING_DAYS / len(d)) - 1
    maxdd = (eq / eq.cummax() - 1).min()
    sharpe = d.mean() / d.std() * np.sqrt(TRADING_DAYS) if d.std() > 0 else np.nan
    downside = np.sqrt((np.minimum(d, 0) ** 2).mean())
    sortino = d.mean() / downside * np.sqrt(TRADING_DAYS) if downside > 0 else np.nan
    calmar = cagr / abs(maxdd) if maxdd < 0 else np.nan
    return {"CAGR": cagr, "MaxDD": maxdd, "Sharpe": sharpe,
            "Sortino": sortino, "Calmar": calmar,
            "TotalReturn": eq.iloc[-1] - 1}


def trade_stats(regime: pd.Series, close: pd.Series) -> dict:
    """Trade-level statistics: a 'trade' is one contiguous RIDE (invested) segment."""
    pos = positions(regime).reindex(close.index).fillna(1.0).astype(bool)
    r_index = close.pct_change()
    block = (pos != pos.shift()).cumsum()
    rets, lens = [], []
    for _, g in r_index.groupby(block):
        if pos.loc[g.index[0]]:
            rets.append((1 + g).prod() - 1)
            lens.append(len(g))
    rets = np.array(rets)
    return {"num_trades": len(rets),
            "win_pct": float((rets > 0).mean()) if len(rets) else np.nan,
            "avg_trade": float(rets.mean()) if len(rets) else np.nan,
            "avg_hold_days": float(np.mean(lens)) if lens else np.nan,
            "time_invested": float(pos.mean())}


# ---------------------------------------------------------------------------
# Walk-forward analysis
# ---------------------------------------------------------------------------
def walk_forward(close: pd.Series, grid=(50, 75, 100, 125, 150, 175, 200),
                 is_len: int = 1260, oos_len: int = 252) -> pd.Series:
    """Rolling walk-forward: on each step pick the primary SMA that maximizes in-sample
    Sharpe, apply it to the next unseen out-of-sample window, roll forward. Returns the
    stitched out-of-sample daily-return series (no look-ahead, no in-sample overlap)."""
    strat = {n: backtest(close, build_regime(close, primary=n)) for n in grid}
    R = close.pct_change().dropna()
    segs, i = [], is_len
    while i + oos_len <= len(R):
        is_idx, oos_idx = R.index[i - is_len:i], R.index[i:i + oos_len]
        best = max(grid, key=lambda n: (lambda x: x.mean() / x.std() if x.std() > 0 else -9)
                   (strat[n].loc[is_idx].dropna()))
        segs.append(strat[best].loc[oos_idx])
        i += oos_len
    return pd.concat(segs)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def fetch(ticker: str, start: str = "2000-01-01", end: str | None = None) -> pd.Series:
    """Download adjusted daily closing prices via yfinance.
    Indian indices: '^BSESN' (Sensex), '^NSEI' (Nifty). US: '^GSPC' (S&P 500)."""
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"no data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna()


# ---------------------------------------------------------------------------
# End-to-end runner
# ---------------------------------------------------------------------------
def run(ticker: str = "^BSESN", start: str = "2000-01-01", end: str | None = None,
        warmup_start: str = "1998-06-01", cash_rate: float = 0.0) -> dict:
    """Fetch, build the regime, backtest, and report strategy vs buy-and-hold."""
    close = fetch(ticker, start=warmup_start, end=end)
    regime = build_regime(close)
    strat = backtest(close, regime, cash_rate).loc[start:]
    bench = close.pct_change().loc[start:]
    return {"ticker": ticker,
            "period": (strat.index[0].date(), strat.index[-1].date()),
            "strategy": metrics(strat),
            "benchmark": metrics(bench),
            "trades": trade_stats(regime.loc[start:], close.loc[start:]),
            "current_state": "RIDE" if bool(regime.iloc[-1]) else "PROTECT",
            "regime": regime, "strat_returns": strat, "bench_returns": bench}


def _fmt(m):
    return (f"CAGR {m['CAGR']:+.1%} | MaxDD {m['MaxDD']:+.1%} | Sharpe {m['Sharpe']:.2f} "
            f"| Sortino {m['Sortino']:.2f} | Calmar {m['Calmar']:.2f}")


if __name__ == "__main__":
    import sys
    tk = sys.argv[1] if len(sys.argv) > 1 else "^BSESN"
    res = run(tk)
    print(f"\nRegime Overlay | {tk} | {res['period'][0]} -> {res['period'][1]}")
    print(f"  Strategy : {_fmt(res['strategy'])}")
    print(f"  BuyHold  : {_fmt(res['benchmark'])}")
    t = res["trades"]
    print(f"  Trades   : {t['num_trades']} | win {t['win_pct']:.0%} | "
          f"avg {t['avg_trade']:+.1%} | invested {t['time_invested']:.0%}")
    print(f"  Current regime state: {res['current_state']}")
    wf = walk_forward(fetch(tk, start="1998-06-01"))
    print(f"  Walk-forward (OOS {wf.index[0].date()}->{wf.index[-1].date()}): {_fmt(metrics(wf))}")
