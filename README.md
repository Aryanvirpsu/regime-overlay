# Market-Regime Allocation Overlay

A simple, pre-committed **market-regime filter** for broad equity indices that **approximately
halves maximum drawdown** while improving risk-adjusted performance versus buy-and-hold — without
any continual parameter optimization.

> **What it is:** a drawdown-reduction *risk overlay*, not a return-generator.
> **What it is not:** a crash predictor. It is **reactive by design** — it responds to trend
> regime, it does not forecast.

---

## The rule

```
Hold the index while  Close > SMA-100
Rotate to cash while  Close < SMA-100

Dormant SMA-200 fallback takes over ONLY when BOTH:
  (a) the SMA-100 regime has flipped >= 9 times in the last 90 days   (sustained whipsaw), AND
  (b) Close < SMA-200                                                  (a genuine grind)
```

Positions use a **one-day lag** (act on yesterday's close) — no look-ahead.

## Headline results (BSE Sensex, 2000–2026, gross)

| Metric | Overlay | Buy & Hold |
|---|---:|---:|
| CAGR | 12.6% | 11.2% |
| **Max Drawdown** | **−27.5%** | **−60.9%** |
| Sharpe | 0.92 | 0.60 |
| Sortino | 1.38 | 0.84 |
| Calmar | 0.46 | 0.18 |

Validated by **walk-forward analysis** (21 years out-of-sample), a **parameter-sensitivity
plateau**, a **randomized-timing null** (p ≈ 0.002), and **Deflated Sharpe** analysis (≈ 1.00).
A key finding: **annual re-optimization of the moving-average length adds essentially no value
over a fixed SMA-100.**

## Figures

Note how the overlay (blue) goes *flat* through 2008 and 2020 — sitting in cash while
buy-and-hold (orange) crashes.

![Equity curve](figures/fig1_equity_curve.png)
![Drawdown](figures/fig2_drawdown.png)
![Regime timeline](figures/fig3_regime_timeline.png)

More in [`figures/`](figures/): parameter-sensitivity plateau, walk-forward (adaptive ≈ fixed),
cross-market (India vs US), and rolling 1-year Sharpe. Regenerate all with `python figures.py`
(requires `matplotlib`).

## Honest caveats

- The **excess return over buy-and-hold is modest** and is approximately neutralized by realistic
  short-term capital-gains taxation unless idle cash earns a positive yield.
- The **optimal look-back is market-specific** (SMA-100 for Indian indices; the S&P 500 prefers
  SMA-200). Do not reuse the parameter across markets without re-validation.
- **Apply to a diversified index, not single stocks** — single-stock price series are too noisy
  for moving-average regime timing.
- Backtests are gross of slippage and assume signal-close execution; live use needs next-open
  execution modeling and explicit costs.

See `WHITEPAPER.md` for full methodology, statistical tests, and limitations.

## Install

```bash
pip install -r requirements.txt
```

## Usage

```python
from regime_overlay import run, build_regime, backtest, metrics, walk_forward, fetch

# End-to-end on the Sensex
res = run("^BSESN", start="2000-01-01")
print(res["strategy"])     # {'CAGR':..., 'MaxDD':..., 'Sharpe':..., ...}
print(res["benchmark"])
print(res["current_state"])  # 'RIDE' or 'PROTECT' as of the latest bar

# Build the regime yourself
close  = fetch("^NSEI", start="2005-01-01")
regime = build_regime(close, primary=100)   # boolean: True = invested
strat  = backtest(close, regime)            # daily strategy returns

# Walk-forward out-of-sample equity
wf = walk_forward(close)
print(metrics(wf))
```

Or from the command line:

```bash
python regime_overlay.py ^BSESN     # Sensex
python regime_overlay.py ^NSEI      # Nifty 50
python regime_overlay.py ^GSPC      # S&P 500 (note: prefers SMA-200)
```

## API

| Function | Purpose |
|---|---|
| `fetch(ticker, start, end)` | download adjusted daily closes (yfinance) |
| `build_regime(close, primary=100, fallback=200, ...)` | boolean regime (True = invested) |
| `positions(regime)` | one-day-lagged tradeable positions (no look-ahead) |
| `backtest(close, regime, cash_rate=0.0)` | daily strategy returns |
| `metrics(daily)` | CAGR, MaxDD, Sharpe, Sortino, Calmar, TotalReturn |
| `trade_stats(regime, close)` | win %, #trades, avg trade, avg hold, time invested |
| `walk_forward(close, grid, is_len, oos_len)` | stitched out-of-sample returns |
| `run(ticker, start, end)` | end-to-end strategy vs benchmark |

## Data

Public data via [`yfinance`](https://github.com/ranaroussi/yfinance) (Yahoo Finance).
Tickers: `^BSESN` (Sensex), `^NSEI` (Nifty 50), `^GSPC` (S&P 500).

## Disclaimer

This is research code for **educational purposes only** and is **not investment advice**.
Backtested results are hypothetical and do not guarantee future performance. Consult a qualified
financial and tax professional before acting.

## License

MIT — see `LICENSE`.
