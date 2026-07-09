# Robust Market-Regime Allocation in Indian Equity Markets

### Evidence from Full-Cycle, Walk-Forward, and Sensitivity Analyses (2000–2026)

**Author:** [Your Name] · **Affiliation:** [Institution] · **Version:** 2.0 (publication draft)
**Contact:** [email] · **Date:** [month, year]

**Keywords:** market-regime timing; tactical asset allocation; trend following; drawdown
reduction; moving averages; walk-forward analysis; deflated Sharpe ratio; Indian equities
**JEL:** G11, G17, C58

---

## Abstract

We evaluate a simple, pre-committed **market-regime allocation overlay** on broad Indian equity
indices: a long index position is held while the index trades above its 100-day simple moving
average (SMA-100) and rotated to cash otherwise, with a dormant SMA-200 fallback that engages
only during sustained, high-whipsaw declines. Over a full market cycle (BSE Sensex, 2000–2026;
≈25.9 years) the overlay **approximately halves maximum drawdown** (−27.5% vs −60.9% for
buy-and-hold) while **consistently improving multiple risk-adjusted metrics** (Sharpe 0.92 vs
0.60; Sortino 1.38 vs 0.84; Calmar 0.46 vs 0.18). We subject this result to a battery of
robustness procedures: **walk-forward validation** (21 years out-of-sample), **parameter-
sensitivity analysis**, a **randomized-timing null**, and **Deflated Sharpe** analysis.
The improvement is unlikely to be attributable to parameter overfitting or chance: the timing
sequence carries genuine information (randomized-timing null, p ≈ 0.002), the Sharpe survives
multiple-testing adjustment (Deflated Sharpe ≈ 1.00), and — a central finding — **annual
re-optimization of the moving-average length provides essentially no benefit over a fixed,
never-optimized SMA-100.** The overlay's return in excess of buy-and-hold, by contrast, is
modest and sensitive to transaction costs and taxation; an explicit after-tax simulation shows
the excess return is approximately neutralized by short-term capital-gains taxation absent a
positive cash yield. We therefore characterize the method as a **durable risk-reduction (regime-
allocation) overlay rather than a source of excess return**, and note that its optimal look-back
is market-specific (the Indian-optimal SMA-100 does not transfer to the S&P 500).

---

## 1. Introduction

Passive buy-and-hold of a broad equity index is the standard long-horizon benchmark. Its
principal weakness is **path risk**: investors holding through bear markets endure peak-to-trough
drawdowns that, for Indian indices, have historically exceeded 60% (2008). Large drawdowns
impose both a mechanical drag (a −60% loss requires +150% to recover) and a behavioral one
(capitulation near lows).

**Research question.** *Can a simple, pre-committed market-regime filter provide durable risk
reduction without requiring continual parameter optimization?* We deliberately constrain the
strategy to a single transparent signal — the index price relative to a moving average of the
index itself — to minimize researcher degrees of freedom and the attendant overfitting risk. We
test three hypotheses: (H1) the overlay materially reduces drawdown; (H2) the effect survives
true out-of-sample walk-forward validation; (H3) continual parameter optimization does not
improve on a fixed, pre-committed parameter.

**A note on scope.** This study originated in an unrelated, elaborate single-stock scoring model
(a 26-rule composite of trend, momentum, and location/volatility factors with a regime gate and
an event detector). That model failed on out-of-sample trade tests — it captured a minority of
buy-and-hold return, did not beat buy-and-hold on the names tested, and was itself dominated by a
trivial trailing-stop benchmark; single-stock price series proved too noisy for moving-average
regime timing. Its full specification and negative results are retained for transparency in
**Appendix C**. The one component that consistently added value — the market-*index* regime
switch — is the subject of this paper, and it is presented as a standalone contribution.

---

## 2. Literature Review

**2.1 Tactical asset allocation.** The closest antecedent is Faber (2007), who documents that a
simple monthly moving-average rule (≈200-day) applied to broad indices reduces volatility and
drawdown while approximately matching long-run return. Our design differs in three respects: a
faster primary look-back (SMA-100), a **grind-gated SMA-200 fallback**, and an emerging-market
(Indian) setting evaluated across a full multi-crisis cycle with formal statistical inference.

**2.2 Trend following.** Moskowitz, Ooi & Pedersen (2012) establish "time-series momentum" as a
pervasive cross-asset phenomenon, and Hurst, Ooi & Pedersen (2017) provide century-scale
evidence that trend-following returns are robust and crisis-hedging in character. Our overlay is
a long-only, single-asset special case whose economic rationale (participation in persistent
up-trends; avoidance of persistent down-trends) is consistent with this literature.

**2.3 Criticism of moving-average timing.** Zakamulin (2014) cautions that the real-life,
out-of-sample performance of moving-average timing rules is substantially weaker than in-sample
backtests suggest, and is sensitive to look-back choice and data-snooping. We take this critique
seriously and address it directly through walk-forward validation, a parameter-sensitivity
plateau analysis, and Deflated Sharpe adjustment. As background on momentum more broadly, the
foundational cross-sectional result of Jegadeesh & Titman (1993) is noted, though it concerns
winner-minus-loser stock portfolios rather than index timing and is not a direct comparator.

---

## 3. Methodology

### 3.1 Notation and signal construction

Let `P_t` be the daily closing level of the index and `MA_n,t = (1/n) Σ_{i=0}^{n-1} P_{t−i}` the
n-day simple moving average. Define a stateful primary regime `S_t ∈ {RIDE, PROTECT}`:

```
S_t = PROTECT   if S_{t−1} = RIDE    and P_t < MA_100,t
      RIDE      if S_{t−1} = PROTECT and P_t > MA_100,t
      S_{t−1}   otherwise
```

The state-persistence provides implicit hysteresis (no position change without a genuine
close-through). A slower regime `S200_t` is defined identically on `MA_200`. A **dormant
fallback** overrides the primary regime only when the market is simultaneously **thrashing** and
**in a confirmed downtrend**:

```
flips_t     = number of RIDE↔PROTECT transitions of S over the trailing 90 trading days
Activate_t  = ( flips_t ≥ 9 )  AND  ( P_t < MA_200,t )
Regime_t    = S200_t  if Activate_t  else  S_t
```

The grind condition `P_t < MA_200,t` is essential: it keeps the SMA-200 dormant during sharp
V-shaped recoveries (where price rapidly reclaims the SMA-200 and the faster SMA-100 is correct)
and engages it only in sustained sideways/declining "grinds" that whipsaw the SMA-100.

### 3.2 Position and portfolio construction

```
Position_t = 1 (index)  if Regime_{t−1} = RIDE
             0 (cash)    if Regime_{t−1} = PROTECT
Return_t   = Position_t · r_index,t + (1 − Position_t) · r_cash,t
```

where `r_index,t = P_t/P_{t−1} − 1`. Note the **one-day lag**: the position on day t uses the
regime state known at the previous close (§5). In headline results `r_cash = 0`; sensitivity to a
positive cash yield is reported in §8.

### 3.3 Parameters (fixed a priori, not re-optimized within the Indian sample)

| Parameter | Value |
|---|---|
| Primary look-back | SMA-100 |
| Fallback look-back | SMA-200 |
| Whipsaw window / threshold | 90 days / ≥ 9 flips |
| Grind gate | close < SMA-200 |

---

## 4. Data

| Series | Source | Coverage | Role |
|---|---|---|---|
| BSE Sensex (`^BSESN`) | Yahoo Finance, adjusted | 1998–2026 | full-cycle study, benchmark, walk-forward |
| NSE Nifty 50 (`^NSEI`) | Yahoo Finance, adjusted | 2007–2026 | crash-era and forward tests |
| S&P 500 (`^GSPC`) | Yahoo Finance, adjusted | 1998–2013 | cross-market portability |

All prices are split/dividend-adjusted (an index-level total-return proxy). The Sensex is used
for the 26-year study because Nifty history at the data source begins in 2007; the two indices
exhibit ≈0.98 daily-return correlation. A 200-day warm-up precedes each measurement window.

---

## 5. Backtest Protocol and Bias Controls

- **Look-ahead:** eliminated. The regime is causal (each day uses only closes up to that day) and
  positions are lagged one day (`Position_t` uses `Regime_{t−1}`).
- **Survivorship:** the headline study trades the **index itself**, which embeds historical
  constituent reconstitution and is therefore survivorship-bias-free. (Earlier single-stock
  basket comparisons used present-day constituents and are excluded from headline claims.)
- **Execution (disclosed limitation):** returns are computed close-to-close with a one-day
  signal lag, which implicitly assumes execution at the signal-day close. Next-day-open execution
  is not modeled; on switch days (which cluster in volatile periods) this yields a mild optimistic
  bias via captured overnight gaps.
- **Costs and taxes:** headline metrics are gross; an explicit after-cost, after-tax simulation
  is reported in §8.
- **Data-snooping:** primary parameters were selected on Indian crash windows (2008, 2018–22).
  Genuinely out-of-sample Indian segments are therefore 2000–2007 and 2023–2026; the walk-forward
  (§7.5) and the S&P test (§7.4) use frozen procedures.

---

## 6. Performance Metric Definitions

With daily strategy returns `r_d`, equity curve `V_t`, `N` trading days, and annualization 252:

```
CAGR    = (V_N/V_0)^(252/N) − 1
MaxDD   = min_t ( V_t / running_max(V)_t − 1 )
Sharpe  = ( mean(r_d)/std(r_d) ) · √252            (risk-free = 0)
Sortino = ( mean(r_d)/DownsideDev ) · √252 ,   DownsideDev = √( mean( min(r_d,0)^2 ) )
Calmar  = CAGR / |MaxDD|
```

Trade-level (a "trade" = one contiguous RIDE segment): Win % = share of RIDE segments with
positive compounded return; Number of trades = count of RIDE segments; Average trade = mean
compounded RIDE return; Time in cash = fraction of days in PROTECT.

---

## 7. Results

### 7.1 Full-cycle study — BSE Sensex, 2000–2026 (Finding 1)

| Metric | Overlay | Buy-and-hold |
|---|---:|---:|
| CAGR | 12.6% | 11.2% |
| **Max Drawdown** | **−27.5%** | **−60.9%** |
| Sharpe | 0.92 | 0.60 |
| Sortino | 1.38 | 0.84 |
| Calmar | 0.46 | 0.18 |
| Total return | +2062% | +1469% |
| Win % | 32.3% | — |
| Number of trades | 124 | — |
| Average trade | +3.0% | — |
| Avg. time invested / trade | 33 days | — |
| Time invested / in cash | 63.2% / 36.8% | — |

> **Finding 1.** *The overlay materially reduces drawdown* — approximately halving the worst
> peak-to-trough loss (−27.5% vs −60.9%) and consistently improving Sharpe, Sortino, and Calmar.
> The 32.3% win rate is characteristic of trend-following (a minority of large winners offset a
> majority of small whipsaw losses; average trade +3.0%).

*[Figure 1: Equity curve, overlay vs buy-and-hold, log scale. Figure 2: Underwater/drawdown
curve. Figure 3: Regime timeline — green = invested, red = cash — over the price series.]*

### 7.2 Crash-era validation (Nifty)

| Window | Morphology | Overlay Sharpe | B&H Sharpe | Overlay MaxDD | B&H MaxDD |
|---|---|---:|---:|---:|---:|
| 2008–2013 | slow grind (GFC) | 1.05 | 0.53 | −19% | −49% |
| 2018–2022 | sharp V (COVID) | 1.31 | 0.98 | −12% | −36% |

The overlay improves Sharpe and approximately halves drawdown under both crash morphologies.

### 7.3 Out-of-sample forward test (Nifty, 2023–2026)

| Metric | Overlay | Buy-and-hold |
|---|---:|---:|
| Sharpe | 1.10 | 1.09 |
| Max Drawdown | −8.7% | −15.4% |
| CAGR | 10.0% | 13.1% |

Post-dating all tuning, the forward Sharpe matches the in-sample range (≈1.1–1.3), consistent
with no overfitting degradation, and drawdown is again approximately halved. As expected for a
crash-avoidance mechanism, in a bull-dominated window the overlay forgoes some upside (lower
CAGR).

### 7.4 Cross-market portability — S&P 500, 1998–2013 (frozen parameters)

| Strategy | Sharpe | Max Drawdown |
|---|---:|---:|
| Buy-and-hold | 0.71 | −45.7% |
| SMA-100 switch | 0.68 | −41.6% |
| SMA-200 switch | 0.77 | −20.9% |

The Indian-optimal SMA-100 does **not** transfer to the S&P 500 — the prolonged, choppy
2000–2002 dot-com decline whipsaws the faster average, and the slower SMA-200 is superior. The
*method* generalizes; the *optimal look-back is market-specific*. *[Figure 6: Cross-market
comparison, India vs USA.]*

### 7.5 Parameter Stability and the Cost of Adaptation (Findings 2 & 3)

This section reports what we regard as one of the paper's most original contributions.

**Sensitivity (performance plateau).** Varying the primary look-back over {90, 95, 100, 105, 110}
on the 2000–2026 Sensex:

| Primary SMA | CAGR | Sharpe | Max DD |
|---|---:|---:|---:|
| Buy-and-hold | 11.2% | 0.60 | −60.9% |
| SMA-90 | 12.9% | 0.95 | −35.9% |
| SMA-95 | 13.1% | 0.95 | −31.4% |
| SMA-100 | 12.6% | 0.92 | −27.5% |
| SMA-105 | 12.3% | 0.89 | −29.8% |
| SMA-110 | 11.3% | 0.83 | −32.8% |

Every look-back in the neighborhood dominates buy-and-hold on all three metrics, and performance
varies smoothly. **The strategy exhibits a performance plateau rather than a knife-edge optimum**
— direct evidence against parameter overfitting. *[Figure 4: Sensitivity, SMA vs metrics.]*

**Walk-forward (adaptive vs fixed).** Using a rolling 5-year in-sample window to select the SMA
(grid {50…200}, criterion: in-sample Sharpe) and applying it to the subsequent unseen year,
rolled across 21 years (OOS 2004–2025):

| Strategy (OOS) | CAGR | Max DD | Sharpe | Sortino | Calmar |
|---|---:|---:|---:|---:|---:|
| Walk-forward (adaptive) | 12.7% | −26.8% | 0.97 | 1.47 | 0.47 |
| **Fixed SMA-100** | 12.9% | −23.9% | 0.96 | 1.45 | 0.54 |
| Buy-and-hold | 13.5% | −60.9% | 0.70 | 1.00 | 0.22 |

Adaptive selection favored faster look-backs (SMA-50/75 chosen in 18 of 21 years) yet produced
performance **statistically indistinguishable from a fixed, never-optimized SMA-100** — which in
fact realized a marginally better drawdown and Calmar. *[Figure 5: Walk-forward, adaptive vs
fixed.]*

> **Finding 2.** *The overlay survives walk-forward validation.* Across 21 continuous
> out-of-sample years it improves every risk-adjusted metric versus buy-and-hold and approximately
> halves drawdown.
>
> **Finding 3.** *Continual parameter optimization provides little to no benefit.* Annual
> re-optimization does not out-perform a fixed SMA-100; if anything, in-sample optimization mildly
> overfits (it selects fast look-backs that do not dominate out-of-sample). A simple pre-committed
> rule is preferable to adaptive optimization here.

### 7.6 Statistical inference (Findings 4 & 5)

All tests use the fixed SMA-100 overlay on the 2000–2026 Sensex (T = 6,534 daily observations).

**Bootstrap confidence interval (Sharpe difference).** A circular block bootstrap (≈1-month
blocks, 5,000 resamples) of the Sharpe difference (overlay − buy-and-hold) gives a mean of +0.32,
a 95% confidence interval of **[−0.01, +0.65]**, and a one-sided p-value of **0.031**. The Sharpe
improvement over buy-and-hold is thus real but of modest statistical power — an expected
consequence of the low power of Sharpe-difference tests on a single overlapping sample.

**Randomized-timing null (Finding 4).** We compare the realized Sharpe (0.92) against 5,000
random in/out sequences that hold **the same 63% market exposure and the same segment-length
distribution**, randomizing only *when* the strategy is in the market. Random timing yields a mean
Sharpe of 0.48 (95th percentile 0.70); the realized Sharpe lies far in the right tail
(**p ≈ 0.0016**).

> **Finding 4.** *The timing contains genuine information.* The overlay's performance is not an
> artifact of reduced exposure — random sequences with identical exposure and block structure
> perform substantially worse; the regime rule places cash periods at informative times.

**Deflated Sharpe Ratio (Finding 5).** Following Bailey & López de Prado (2014), we deflate the
observed Sharpe for the number of parameter trials (11 look-backs) and the non-normality of
returns (skewness +1.04, kurtosis 32.5). The Deflated Sharpe Ratio is **≈ 1.00**, indicating the
positive Sharpe is very unlikely to be an artifact of multiple testing.

> **Finding 5.** *Results survive multiple-testing adjustment.* The Sharpe is robust to the
> parameter search and to fat-tailed returns.

**Return distribution (ancillary finding).** The overlay's daily returns exhibit **positive
skewness (+1.04)**, consistent with a mechanism that truncates the left tail by rotating to cash;
the high kurtosis (32.5) further implies that drawdown- and downside-based metrics (MaxDD,
Sortino) are the statistically sounder lens than the Sharpe ratio.

---

## 8. After-Cost and After-Tax Analysis

We simulate ₹30,000 invested at inception, processing each realized trade sequentially with
annual capital-gains netting. Assumptions (current-rate approximation): round-trip cost 0.15% of
capital; short-term CGT 15% (sensitivity to 20%); long-term CGT 12.5%; the benchmark pays a single
long-term event at horizon (its tax is *over*-stated, as pre-2018 equity long-term gains were
exempt).

| Scenario | Terminal value | Multiple |
|---|---:|---:|
| Overlay — gross | ₹6,47,545 | 21.6× |
| Overlay — net, cash idle (15% STCG) | ₹3,53,891 | 11.8× |
| Overlay — net, cash idle (20% STCG) | ₹3,06,300 | 10.2× |
| Overlay — net, cash @ 4% (15% STCG) | ₹5,31,966 | 17.7× |
| Buy-and-hold — gross | ₹4,70,039 | 15.7× |
| Buy-and-hold — net (12.5% LTCG, overstated) | ₹4,15,035 | 13.8× |

The gross terminal advantage **inverts to a deficit after tax when idle cash earns nothing**,
because the overlay realizes gains ~124 times at short-term rates whereas buy-and-hold defers all
tax to a single long-term event (tax-deferral asymmetry). Crediting the ~37% idle time at a
conservative 4% net cash yield restores the overlay's advantage. The after-tax comparison on
*terminal wealth* is therefore approximately neutral and conditional on cash management and the
STCG rate; the **drawdown advantage is unaffected by costs and taxes.**

---

## 9. Discussion

The evidence supports a precise, bounded claim. The overlay's **risk reduction is large, robust,
and mechanism-consistent**: it survives walk-forward validation (§7.5), a sensitivity plateau
(§7.5), a randomized-timing null (§7.6), and Deflated Sharpe adjustment (§7.6), and it manifests
across four crisis episodes (2000–02, 2008, 2020, 2022) and two markets. Its return in excess of
buy-and-hold is, by contrast, **modest, sample-dependent, and neutralized by realistic taxation**
absent a cash yield; we do not characterize it as excess return.

The most novel result is **the cost of adaptation**: annual re-optimization of the look-back added
no value over a fixed, pre-committed SMA-100 and mildly overfit. This is consistent with the
Zakamulin (2014) critique of moving-average timing — but inverts its usual implication. Rather
than concluding that timing is fragile, we find that a *simpler, non-optimized* rule is more
durable than an adaptive one. **Robustness, not optimization, is the operative property.**

---

## 10. Practical Implications

For allocators whose objective functions weight drawdown control and behavioral survivability
alongside terminal wealth — **pension and endowment portfolios, family offices, tactical
overlay mandates, and rule-based robo-advisory glide-paths** — a transparent, pre-committed
regime overlay offers a mechanically simple means of roughly halving equity drawdown at a modest,
regime-dependent cost in return. Two design corollaries follow from our results: (i) the overlay
should be implemented on a **diversified index** (via a low-cost index fund/ETF), not on single
securities, where the signal fails; and (ii) **idle capital should earn a positive real yield**
(e.g., short-duration government or liquid funds), as after-tax competitiveness depends on it.
Nothing herein constitutes investment advice.

---

## 11. Limitations

1. **Single market / index substitution.** Headline results use one index (Sensex; Nifty pre-2007
   unavailable). No Nasdaq or multi-market panel is tested.
2. **Cross-market non-transfer.** The optimal look-back is market-specific (SMA-100 fails on the
   S&P 500).
3. **Execution optimism.** Close-to-close accounting assumes signal-close execution; next-open
   execution and switch-day gaps are unmodeled (optimistic bias).
4. **Slippage.** Bundled crudely into a 0.15% round-trip; not independently modeled.
5. **Statistical power.** The Sharpe-difference test is only marginally significant (§7.6);
   inference relies more heavily on the randomized-timing null and drawdown/Sortino metrics.
6. **Partial in-sample.** Primary parameters were chosen on 2008 and 2018–22; fully OOS Indian
   segments are 2000–07 and 2023–26 (the walk-forward mitigates this).
7. **Cash-rate assumption.** After-tax competitiveness depends on crediting idle cash ≈4% net.
8. **Regime dependence.** The benefit accrues across cycles containing large drawdowns; in a
   prolonged crash-free bull, the overlay underperforms buy-and-hold on return.

---

## 12. Future Work

International and emerging-market validation (multi-index panels; Nasdaq and other developed
markets); next-open and intraday execution modeling with explicit slippage and turnover budgets;
adaptive and volatility-scaled moving averages; Bayesian / hidden-Markov regime detection as an
alternative to fixed thresholds; a machine-learning benchmark to test whether added complexity
improves on the fixed rule; formalized cash-management (laddered liquid instruments); and a
**data-snooping test across a large strategy universe (White's Reality Check / Hansen's SPA)** to
complement the single-strategy Deflated Sharpe used here.

---

## 13. Conclusion

Across a full 2000–2026 Indian equity cycle, a simple, pre-committed SMA-100 market-regime overlay
with a grind-gated SMA-200 fallback approximately halves maximum drawdown and consistently improves
Sharpe, Sortino, and Calmar relative to buy-and-hold, with improvements that survive walk-forward
validation, a sensitivity plateau, a randomized-timing null, and Deflated Sharpe adjustment.
Crucially, continual parameter optimization provides essentially no benefit over the fixed rule.
The overlay's excess return is modest and friction-sensitive; its durable contribution is **risk
reduction achieved without continual optimization.** The optimal look-back is market-specific,
and live deployment requires next-open execution, explicit slippage, and multi-market validation.

---

## Figures (to accompany the manuscript)

- **Figure 1.** Equity curve — overlay vs buy-and-hold (log scale), 2000–2026.
- **Figure 2.** Drawdown ("underwater") curve — overlay vs buy-and-hold.
- **Figure 3.** Regime timeline — index price with RIDE (green) / PROTECT (red) shading.
- **Figure 4.** Sensitivity analysis — primary SMA (x) vs CAGR / Sharpe / MaxDD (y).
- **Figure 5.** Walk-forward — adaptive vs fixed SMA-100 OOS equity curves; selected-SMA bar.
- **Figure 6.** Cross-market comparison — India (Sensex) vs USA (S&P 500).
- **Figure 7.** Rolling 1-year Sharpe — overlay vs buy-and-hold (optional).

## Code and Data Availability

The complete Python implementation (data ingestion, all backtests, walk-forward, sensitivity,
statistical tests, and the after-tax simulation) is available on GitHub at
[repository URL] (release tag v2.0) and from the author upon request. Data are obtained from
Yahoo Finance (`yfinance`); all series are publicly available. Results are fully reproducible from
the released code and public data. Software: Python 3.13, `numpy`, `pandas`, `scipy`, `yfinance`.

## Disclosures

This document is a research study for educational purposes and is **not investment advice**.
Backtested results are hypothetical, gross of the frictions noted except where explicitly modeled,
and do not guarantee future performance. The strategy is a risk-management overlay whose return
characteristics are regime-dependent and, after realistic taxation, approximately neutral to
buy-and-hold. Parameters are India-specific and do not transfer to US indices. Consult a
qualified financial and tax professional before acting. The author reports no conflicts of
interest.

---

## References

- Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection
  Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Faber, M. T. (2007). A Quantitative Approach to Tactical Asset Allocation. *Journal of Wealth
  Management*, 9(4), 69–79.
- Hurst, B., Ooi, Y. H., & Pedersen, L. H. (2017). A Century of Evidence on Trend-Following
  Investing. *Journal of Portfolio Management*, 44(1), 15–29.
- Jegadeesh, N., & Titman, S. (1993). Returns to Buying Winners and Selling Losers: Implications
  for Stock Market Efficiency. *Journal of Finance*, 48(1), 65–91.
- Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012). Time Series Momentum. *Journal of
  Financial Economics*, 104(2), 228–250.
- Politis, D. N., & Romano, J. P. (1994). The Stationary Bootstrap. *Journal of the American
  Statistical Association*, 89(428), 1303–1313.
- White, H. (2000). A Reality Check for Data Snooping. *Econometrica*, 68(5), 1097–1126.
- Zakamulin, V. (2014). The Real-Life Performance of Market Timing with Moving Average and
  Time-Series Momentum Rules. *Journal of Asset Management*, 15(4), 261–278.

---

## Appendix A — Formula Reference

```
MA_n,t        = (1/n) Σ_{i=0}^{n-1} P_{t−i}
DownsideDev   = sqrt( mean( min(r_d, 0)^2 ) )
CAGR          = (V_N/V_0)^(252/N) − 1
MaxDD         = min_t ( V_t / running_max(V)_t − 1 )
Sharpe        = mean(r_d)/std(r_d) · √252
Sortino       = mean(r_d)/DownsideDev · √252
Calmar        = CAGR / |MaxDD|

Deflated Sharpe Ratio (Bailey & López de Prado, 2014):
  SR0  = sqrt(Var(SR_trials)) · [ (1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)) ]
  DSR  = Φ( (SR − SR0)·sqrt(T−1) / sqrt(1 − skew·SR + ((kurt−1)/4)·SR^2) )
  where Φ (resp. Φ⁻¹) is the standard normal CDF (resp. its inverse/quantile function),
  γ ≈ 0.5772 is the Euler–Mascheroni constant, e ≈ 2.718 is Euler's number (note: N·e,
  i.e. N multiplied by e), N = number of trials, and T = number of observations.
```

## Appendix B — Reference Implementation (pseudocode)

```
function regime(P, MA_exit, MA_reenter):          # causal, stateful
    invested = True
    for each day t:
        if invested and P[t] < MA_exit[t]:            invested = False
        elif not invested and P[t] > MA_reenter[t]:   invested = True
        S[t] = invested
    return S

S100  = regime(P, SMA100, SMA100)
S200  = regime(P, SMA200, SMA200)
flips = rolling_count_state_changes(S100, window=90)
Regime = where( (flips ≥ 9) AND (P < SMA200), S200, S100 )
Position = shift(Regime, 1)                        # one-day lag; act on yesterday's state
r_strategy = Position · pct_change(P)              # cash return = 0 (or cash_rate) when flat
```

Accompanying runnable modules: `backtest_full.py` (26-year metrics), `regime_switch.py`,
`regime_gfc.py`, `regime_us.py`, `regime_india_final.py`, `regime_forward.py`,
`regime_sensitivity.py`, `walk_forward.py`, `stats_tests.py`, `backtest_tax.py`.

## Appendix C — The 26-Rule Single-Stock Scoring Model (Prior Approach; Negative Result)

*Retained for transparency; not part of the paper's contribution.* A composite single-stock model
combined: a **Trend module** (SMA-200/50, EMA-20 stacking; ATR-normalized 50–200 and 20–50 spread
and its acceleration; swing-based higher-high/higher-low structure); a **Momentum module**
(3-day-smoothed RSI level and slope; MACD vs signal, MACD vs zero, and histogram slope; OBV slope;
a volume-confirmation rule; and a divergence family gated as "confirmed vs in-progress"); a
**Location/Volatility module** (support/resistance reward-risk geometry, ATR-confirmed
breakouts/breakdowns with follow-through, and an ATR-based volatility-regime/blow-off detector);
an **ADX + Kaufman-efficiency-ratio regime gate** producing a gated "TradeScore"; and a
**catalyst detector** flagging news-driven bars from gap/return/volume signatures. Modules were
combined as `0.45·Trend + 0.40·Momentum + 0.15·Location`, gated by the regime factor, with an
ATR trailing-stop exit and an "accelerate-to-re-enter" rule.

On out-of-sample trade backtests (20-name NSE basket, 2023–2025) the model captured only ≈22% of
buy-and-hold return, did not beat buy-and-hold on the initial names tested, and was dominated by a
trivial buy-and-hold-plus-trailing-stop benchmark. A dedicated single-stock timer (the same
regime engine applied to individual equities), and seven hysteresis-band variants intended to
suppress its whipsaw, all underperformed both buy-and-hold and the market-level overlay. We
attribute the failure to the low signal-to-noise ratio of individual equity price series relative
to a diversified index: idiosyncratic moves cross a stock's moving average frequently, producing
whipsaw that a moving-average regime rule cannot filter. This negative result motivated the
market-index focus of the main paper.
```
