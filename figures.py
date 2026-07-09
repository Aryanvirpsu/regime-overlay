"""Generate the white-paper / README figures as PNGs into ./figures/.
Palette: Okabe-Ito (colorblind-safe scientific standard). Consistent entity colors,
recessive grid, no dual axes (sensitivity uses small multiples). Run: python figures.py"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from regime_overlay import (fetch, build_regime, backtest, positions, metrics,
                            walk_forward, sma, TRADING_DAYS)

OUT = "figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E9E9E9", "grid.linewidth": 0.8,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.8, "axes.titlesize": 12,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    "axes.titleweight": "bold",
})
# Okabe-Ito (CVD-safe). Fixed entity mapping, never cycled.
C = dict(overlay="#0072B2", bench="#E69F00", adaptive="#009E73", sma200="#D55E00",
         invested="#009E73", cash="#C7C7C7", ink="#222222")

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight"); plt.close(fig)
    print("wrote", f"{OUT}/{name}.png")

# --- shared data (Sensex full cycle) ---
close = fetch("^BSESN", start="1998-06-01")
reg = build_regime(close)
strat = backtest(close, reg).loc["2000":]
bench = close.pct_change().loc["2000":]
eq_s, eq_b = (1 + strat).cumprod(), (1 + bench).cumprod()

# 1. Equity curve (log)
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(eq_b.index, eq_b, color=C["bench"], lw=2, label="Buy & Hold")
ax.plot(eq_s.index, eq_s, color=C["overlay"], lw=2, label="Regime Overlay")
ax.set_yscale("log"); ax.set_ylabel("Growth of 1 (log)")
ax.set_title("Figure 1  ·  Equity Curve — Regime Overlay vs Buy & Hold (BSE Sensex, 2000–2026)")
ax.legend(loc="upper left")
ax.annotate(f"{eq_s.iloc[-1]:.0f}×", (eq_s.index[-1], eq_s.iloc[-1]), color=C["overlay"],
            fontsize=10, fontweight="bold", va="center", xytext=(6, 0), textcoords="offset points")
ax.annotate(f"{eq_b.iloc[-1]:.0f}×", (eq_b.index[-1], eq_b.iloc[-1]), color=C["bench"],
            fontsize=10, fontweight="bold", va="center", xytext=(6, 0), textcoords="offset points")
save(fig, "fig1_equity_curve")

# 2. Drawdown curve
dd_s, dd_b = eq_s / eq_s.cummax() - 1, eq_b / eq_b.cummax() - 1
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.fill_between(dd_b.index, dd_b * 100, 0, color=C["bench"], alpha=0.30, label="Buy & Hold")
ax.fill_between(dd_s.index, dd_s * 100, 0, color=C["overlay"], alpha=0.55, label="Regime Overlay")
ax.set_ylabel("Drawdown (%)")
ax.set_title("Figure 2  ·  Drawdown — max −27.5% (overlay) vs −60.9% (buy & hold)")
ax.legend(loc="lower left")
save(fig, "fig2_drawdown")

# 3. Regime timeline
price = close.loc["2000":]
pos = positions(reg).reindex(price.index).fillna(1.0)
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(price.index, price, color=C["ink"], lw=1.1)
ax.set_yscale("log"); ax.set_ylabel("Sensex (log)")
inb = pos.values.astype(bool); idx = price.index; start = 0
for i in range(1, len(inb) + 1):
    if i == len(inb) or inb[i] != inb[start]:
        ax.axvspan(idx[start], idx[min(i, len(idx) - 1)],
                   color=C["invested"] if inb[start] else C["cash"],
                   alpha=0.16 if inb[start] else 0.30, lw=0)
        start = i
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C["invested"], alpha=0.16, label="RIDE (invested)"),
                   Patch(color=C["cash"], alpha=0.30, label="PROTECT (cash)")], loc="upper left")
ax.set_title("Figure 3  ·  Regime Timeline — green = invested, grey = cash")
save(fig, "fig3_regime_timeline")

# 4. Sensitivity (small multiples — one axis each, no dual-axis)
grid = [80, 90, 95, 100, 105, 110, 120, 140]
rows = {n: metrics(backtest(close, build_regime(close, primary=n)).loc["2000":]) for n in grid}
bh = metrics(bench)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, key, lab in zip(axes, ["CAGR", "Sharpe", "MaxDD"], ["CAGR (%)", "Sharpe", "Max DD (%)"]):
    vals = [rows[n][key] * (100 if key != "Sharpe" else 1) for n in grid]
    bars = ax.bar([str(n) for n in grid], vals, color=C["overlay"], width=0.68)
    bars[grid.index(100)].set_color(C["adaptive"])           # highlight SMA-100
    ref = bh[key] * (100 if key != "Sharpe" else 1)
    ax.axhline(ref, color=C["bench"], ls="--", lw=1.5)
    ax.set_title(lab); ax.set_xlabel("Primary SMA"); ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", visible=False)
axes[0].text(0.02, 0.95, "dashed = buy & hold", transform=axes[0].transAxes,
             color=C["bench"], fontsize=8, va="top")
fig.suptitle("Figure 4  ·  Parameter Sensitivity — a plateau, not a knife-edge (green = SMA-100)",
             fontweight="bold", fontsize=12)
save(fig, "fig4_sensitivity")

# 5. Walk-forward
wf = walk_forward(close)
fixed = backtest(close, build_regime(close, primary=100)).reindex(wf.index)
bhw = close.pct_change().reindex(wf.index)
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot((1 + bhw).cumprod(), color=C["bench"], lw=2, label="Buy & Hold")
ax.plot((1 + fixed).cumprod(), color=C["overlay"], lw=2, label="Fixed SMA-100")
ax.plot((1 + wf).cumprod(), color=C["adaptive"], lw=2, ls=(0, (4, 2)), label="Walk-Forward (adaptive)")
ax.set_yscale("log"); ax.set_ylabel("Growth of 1 (log)")
ax.set_title("Figure 5  ·  Walk-Forward (OOS) — adaptive ≈ fixed SMA-100")
ax.legend(loc="upper left")
save(fig, "fig5_walk_forward")

# 6. Cross-market (grouped bars) — India vs US, Sharpe by strategy
def sharpe_of(px, n):
    return metrics(backtest(px, build_regime(px, primary=n, fallback=n)))["Sharpe"]
ind = fetch("^BSESN", start="1998-06-01")
us = fetch("^GSPC", start="1997-06-01", end="2014-01-01")
data = {"Buy & Hold": [metrics(ind.pct_change().loc["2000":])["Sharpe"], metrics(us.pct_change().loc["1998":])["Sharpe"]],
        "SMA-100": [sharpe_of(ind, 100), sharpe_of(us, 100)],
        "SMA-200": [sharpe_of(ind, 200), sharpe_of(us, 200)]}
x = np.arange(2); w = 0.26
fig, ax = plt.subplots(figsize=(8, 4.4))
for i, (lab, col) in enumerate(zip(["Buy & Hold", "SMA-100", "SMA-200"],
                                   [C["bench"], C["overlay"], C["sma200"]])):
    b = ax.bar(x + (i - 1) * w, data[lab], w, color=col, label=lab)
    ax.bar_label(b, fmt="%.2f", fontsize=8, padding=2)
ax.set_xticks(x); ax.set_xticklabels(["India (Sensex)", "USA (S&P 500)"])
ax.set_ylabel("Sharpe ratio")
ax.set_title("Figure 6  ·  Cross-Market — SMA-100 leads in India, SMA-200 in the US")
ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
save(fig, "fig6_cross_market")

# 7. Rolling 1-year Sharpe
rs = strat.rolling(TRADING_DAYS).mean() / strat.rolling(TRADING_DAYS).std() * np.sqrt(TRADING_DAYS)
rb = bench.rolling(TRADING_DAYS).mean() / bench.rolling(TRADING_DAYS).std() * np.sqrt(TRADING_DAYS)
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.axhline(0, color="#999999", lw=0.8)
ax.plot(rb.index, rb, color=C["bench"], lw=1.6, label="Buy & Hold")
ax.plot(rs.index, rs, color=C["overlay"], lw=1.6, label="Regime Overlay")
ax.set_ylabel("Rolling 1-yr Sharpe")
ax.set_title("Figure 7  ·  Rolling 1-Year Sharpe")
ax.legend(loc="lower left")
save(fig, "fig7_rolling_sharpe")

print("\nAll figures written to ./figures/")
