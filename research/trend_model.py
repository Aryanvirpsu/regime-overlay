"""
Trend Prediction Model v1 — runnable engine.
Implements Steps 1-3 + composite + exit framework from trend-model-v1.md

Input : daily OHLCV DataFrame (columns: Open High Low Close Volume), adjusted.
Output: per-bar DataFrame with every rule contribution, module scores (each +/-100),
        composite (+/-100), band label, and exit signals.

Pure pandas/numpy. All weights/constants are PROVISIONAL priors (see MARKETS), not fitted.
"""
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Market calibration (provisional — fit on data later)
# ----------------------------------------------------------------------------
MARKETS = {
    "INDIA": dict(w_trend=0.45, w_mom=0.40, w_loc=0.15,
                  k4=2.0, k5=2.0, eps_dir=0.05, eps_acc=0.10,
                  vol_weight=0.7, circuit_aware=True),
    "USA":   dict(w_trend=0.45, w_mom=0.40, w_loc=0.15,
                  k4=2.0, k5=2.0, eps_dir=0.05, eps_acc=0.10,
                  vol_weight=1.0, circuit_aware=False),
}

# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
def sma(s, n):  return s.rolling(n).mean()
def ema(s, n):  return s.ewm(span=n, adjust=False).mean()

def rsi(close, n=14):
    d = close.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ru = up.ewm(alpha=1/n, adjust=False).mean()
    rd = dn.ewm(alpha=1/n, adjust=False).mean()
    rs = ru / rd.replace(0, np.nan)
    return (100 - 100/(1+rs)).fillna(50)

def macd(close, fast=12, slow=26, sig=9):
    line = ema(close, fast) - ema(close, slow)
    signal = line.ewm(span=sig, adjust=False).mean()
    return line, signal, line - signal

def atr(df, n=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def obv(df):
    sign = np.sign(df["Close"].diff()).fillna(0)
    return (sign * df["Volume"]).cumsum()

def adx(df, n=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1/n, adjust=False).mean()
    pdi = 100 * plus.ewm(alpha=1/n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean()

def efficiency_ratio(close, n=30):
    """Kaufman ER: net move / total path over n bars. ~1 = clean trend, ~0 = chop."""
    change = (close - close.shift(n)).abs()
    path = close.diff().abs().rolling(n).sum()
    return (change / path.replace(0, np.nan)).clip(0, 1)

# ----------------------------------------------------------------------------
# Swings + S/R + breakout state  (single loop, no look-ahead)
# a swing at bar i (N bars each side) is only CONFIRMED at bar i+N
# ----------------------------------------------------------------------------
def swing_features(df, rsi_s, hist_s, N=5, sr_lookback=120):
    high, low, close = df["High"].values, df["Low"].values, df["Close"].values
    r, h = rsi_s.values, hist_s.values
    n = len(df)

    # detect swing pivots
    is_sh = np.zeros(n, bool); is_sl = np.zeros(n, bool)
    for i in range(N, n - N):
        wl, wr = slice(i - N, i), slice(i + 1, i + N + 1)
        if high[i] > high[wl].max() and high[i] > high[wr].max(): is_sh[i] = True
        if low[i]  < low[wl].min()  and low[i]  < low[wr].min():  is_sl[i] = True

    # confirmation event map: swing i becomes usable at bar i+N
    conf = {}
    for i in range(n):
        if is_sh[i]: conf.setdefault(i + N, []).append(("H", i))
        if is_sl[i]: conf.setdefault(i + N, []).append(("L", i))

    cols = {k: np.full(n, np.nan) for k in
            ["near_res", "near_sup", "last_sh", "prev_sh", "last_sl", "prev_sl",
             "last_sh_rsi", "prev_sh_rsi", "last_sl_rsi", "prev_sl_rsi",
             "last_sh_hist", "prev_sh_hist", "last_sl_hist", "prev_sl_hist"]}
    r3 = np.zeros(n); r4 = np.zeros(n)          # breakout event, follow-through
    sh_hi, sl_lo = [], []                        # confirmed swings: (idx, price)

    brk_dir = 0; brk_level = np.nan; brk_bar = -99
    for t in range(n):
        for typ, i in conf.get(t, []):
            if typ == "H": sh_hi.append(i)
            else:          sl_lo.append(i)

        # nearest resistance/support from confirmed swings
        c = close[t]
        res = [high[i] for i in sh_hi if high[i] > c]
        sup = [low[i]  for i in sl_lo if low[i] < c]
        cols["near_res"][t] = min(res) if res else np.nan
        cols["near_sup"][t] = max(sup) if sup else np.nan

        if len(sh_hi) >= 1:
            cols["last_sh"][t] = high[sh_hi[-1]]; cols["last_sh_rsi"][t] = r[sh_hi[-1]]; cols["last_sh_hist"][t] = h[sh_hi[-1]]
        if len(sh_hi) >= 2:
            cols["prev_sh"][t] = high[sh_hi[-2]]; cols["prev_sh_rsi"][t] = r[sh_hi[-2]]; cols["prev_sh_hist"][t] = h[sh_hi[-2]]
        if len(sl_lo) >= 1:
            cols["last_sl"][t] = low[sl_lo[-1]];  cols["last_sl_rsi"][t] = r[sl_lo[-1]];  cols["last_sl_hist"][t] = h[sl_lo[-1]]
        if len(sl_lo) >= 2:
            cols["prev_sl"][t] = low[sl_lo[-2]];  cols["prev_sl_rsi"][t] = r[sl_lo[-2]];  cols["prev_sl_hist"][t] = h[sl_lo[-2]]

    return cols, r3, r4  # r3/r4 filled in scoring (need ATR/volume) — computed there

# ----------------------------------------------------------------------------
# Full model
# ----------------------------------------------------------------------------
def run(df, market="INDIA"):
    cfg = MARKETS[market]
    df = df.copy()
    C = df["Close"]

    # --- indicators ---
    df["SMA200"], df["SMA50"], df["EMA20"] = sma(C, 200), sma(C, 50), ema(C, 20)
    df["ATR"] = atr(df)
    df["RSI"] = rsi(C)
    df["avgRSI"] = df["RSI"].rolling(3).mean()
    df["macd"], df["sig"], df["hist"] = macd(C)
    df["OBV"] = obv(df)
    df["volMA"] = df["Volume"].rolling(20).mean()
    A = df["ATR"]

    sw, _, _ = swing_features(df, df["RSI"], df["hist"])
    for k, v in sw.items(): df[k] = v

    out = pd.DataFrame(index=df.index)

    # ================= STEP 1 — TREND =================
    ed = cfg["eps_dir"] * A
    out["R1"] = np.where(C - df.SMA200 > ed, 20, np.where(C - df.SMA200 < -ed, -20, 0))
    out["R2"] = np.where(df.SMA50 - df.SMA200 > ed, 12, np.where(df.SMA50 - df.SMA200 < -ed, -12, 0))
    out["R3"] = np.where(df.EMA20 - df.SMA50 > ed, 8, np.where(df.EMA20 - df.SMA50 < -ed, -8, 0))
    sp50 = (df.SMA50 - df.SMA200) / A
    sp20 = (df.EMA20 - df.SMA50) / A
    out["R4"] = np.clip(sp50 * cfg["k4"], -15, 15)
    out["R5"] = np.clip(sp20 * cfg["k5"], -10, 10)
    ea = cfg["eps_acc"]
    d50 = sp50 - sp50.shift(20); d20 = sp20 - sp20.shift(20)
    out["R6"] = np.where(d50 > ea, 12, np.where(d50 < -ea, -12, 0))
    out["R7"] = np.where(d20 > ea, 8, np.where(d20 < -ea, -8, 0))
    hh = df.last_sh > df.prev_sh; ll = df.last_sl > df.prev_sl
    out["R8"] = np.where(df.prev_sh.notna(), np.where(hh, 8, -8), 0)
    out["R9"] = np.where(df.prev_sl.notna(), np.where(ll, 7, -7), 0)
    trend = out[["R1","R2","R3","R4","R5","R6","R7","R8","R9"]].sum(axis=1)
    trend[df.SMA200.isna()] = np.nan
    df["Trend"] = trend
    trend_side = np.sign(trend.fillna(0))
    trend_accel = (out.R6 > 0) | (out.R7 > 0)
    df["TrendAccel"] = trend_accel
    d_trend = trend.diff()

    # ================= STEP 2 — MOMENTUM =================
    m = pd.DataFrame(index=df.index)
    m["R1"] = np.clip((df.avgRSI - 50) * 0.45, -11, 11)
    dr = df.avgRSI - df.avgRSI.shift(5)
    m["R2"] = np.where(dr > 1.0, 7, np.where(dr < -1.0, -7, 0))
    m["R3"] = np.where(df.macd > df.sig, 7, -7)
    m["R4"] = np.where(df.macd > 0, 6, -6)
    dh = df["hist"] - df["hist"].shift(3)
    m["R5"] = np.where(dh > 0, 9, np.where(dh < 0, -9, 0))
    dobv = df.OBV - df.OBV.shift(20)
    m["R6"] = np.where(dobv > 0, 18, np.where(dobv < 0, -18, 0)) * cfg["vol_weight"]
    up = C > C.shift(1); volup = df.Volume > df.volMA
    m["R7"] = np.where(up == volup, 12, -12) * cfg["vol_weight"]   # XNOR: up+expand or down+dry = bullish

    # divergence (from last two confirmed swings)
    bear = (df.last_sh > df.prev_sh) & (df.last_sh_rsi < df.prev_sh_rsi)
    bull = (df.last_sl < df.prev_sl) & (df.last_sl_rsi > df.prev_sl_rsi)
    bear_h = (df.last_sh > df.prev_sh) & (df.last_sh_hist < df.prev_sh_hist)
    bull_h = (df.last_sl < df.prev_sl) & (df.last_sl_hist > df.prev_sl_hist)
    breakdown = (df["macd"] < df["sig"]) | (df["hist"] < 0)
    confirmed = breakdown | (~trend_accel)
    wt = np.where(confirmed, 1.0, 0.25)
    m["R9"]  = np.where(bear, -18, np.where(bull, 18, 0)) * wt
    m["R10"] = np.where(bear_h, -12, np.where(bull_h, 12, 0)) * wt
    mom = m.sum(axis=1); mom[df.SMA200.isna()] = np.nan
    df["Mom"] = mom
    div_confirmed_bear = bear & confirmed

    # ================= STEP 3 — LOCATION / VOLATILITY =================
    L = pd.DataFrame(index=df.index)
    room_up = ((df.near_res - C) / A).fillna(8).clip(upper=8)
    room_dn = ((C - df.near_sup) / A).fillna(8).clip(lower=0.5, upper=8)
    RR = room_up / room_dn
    L["R1"] = np.clip((RR - 1) * 15, -20, 20)
    dist_sup = (C - df.near_sup) / A; dist_res = (df.near_res - C) / A
    L["R2"] = np.where((dist_sup < 0.5) & up, 10,
              np.where((dist_res < 0.5) & ~up, -10, 0))

    # breakout event + follow-through (stateful loop)
    res_prev = df.near_res.shift(1).values; sup_prev = df.near_sup.shift(1).values
    cv, av, vv, vma = C.values, A.values, df.Volume.values, df.volMA.values
    r3 = np.zeros(len(df)); r4 = np.zeros(len(df)); r5 = np.zeros(len(df))
    bdir, blevel, bbar = 0, np.nan, -99
    for t in range(len(df)):
        strong_vol = vv[t] > vma[t]
        if not np.isnan(res_prev[t]) and cv[t] > res_prev[t]:              # broke a ceiling
            if cv[t] > res_prev[t] + av[t] and strong_vol: r3[t] = 20
            else: r3[t] = 8
            bdir, blevel, bbar = 1, res_prev[t], t
        elif not np.isnan(sup_prev[t]) and cv[t] < sup_prev[t]:            # lost a floor
            if cv[t] < sup_prev[t] - av[t] and strong_vol: r3[t] = -20
            else: r3[t] = -8
            bdir, blevel, bbar = -1, sup_prev[t], t
        if bdir != 0 and 0 < t - bbar <= 3 and not np.isnan(blevel):        # follow-through
            if bdir == 1:  r4[t] = 12 if cv[t] > blevel else -12
            else:          r4[t] = -12 if cv[t] < blevel else 12
        if r3[t] != 0 and vv[t] > 1.5 * vma[t]:                             # volume thrust
            r5[t] = 8 * np.sign(r3[t])
    L["R3"], L["R4"], L["R5"] = r3, r4, r5

    atr_ratio = A / A.rolling(100).mean()
    at_high = C >= C.rolling(60).max() * 0.98
    at_low  = C <= C.rolling(60).min() * 1.02
    L["R7"] = np.where((atr_ratio > 2) & at_high, -12,
              np.where((atr_ratio > 2) & at_low, 12, 0))
    contracting = A < A.shift(20)
    L["R6"] = np.where(contracting, 12 * trend_side, 0)
    vol_rising = A > A.shift(5)
    L["R8"] = np.where(vol_rising, 6 * trend_side, -6 * trend_side)
    loc = L.sum(axis=1); loc[df.SMA200.isna()] = np.nan
    df["Loc"] = loc

    # ================= CATALYST DETECTOR (news proxy from price/volume) =========
    # Catalysts (earnings/USFDA/approvals) leave a fingerprint technicals can't fake:
    # a gap + an outsized move + a volume spike. No news feed needed.
    prevC = C.shift(1)
    df["gap_atr"] = (df.Open - prevC) / A
    df["ret_atr"] = (C - prevC) / A
    df["vol_mult"] = df.Volume / df.volMA
    cat = (((df.ret_atr.abs() >= 2.5) & (df.vol_mult >= 2.0)) |
           ((df.gap_atr.abs() >= 1.5) & (df.vol_mult >= 2.0)))
    df["Catalyst"] = cat
    absret = C.pct_change().abs()
    W = 40
    df["CatContrib"] = (absret.where(cat, 0).rolling(W).sum()
                        / absret.rolling(W).sum())          # share of the move that was shocks
    recent_cat = cat.rolling(3).max().fillna(0).astype(bool)  # catalyst in last 3 bars
    df["MoveType"] = np.where(df.CatContrib > 0.35, "CATALYST-driven", "technical")
    df["Confidence"] = np.where(recent_cat, "REACTIVE(post-catalyst)",
                        np.where(df.CatContrib > 0.35, "LOW(news-built)", "HIGH(technical)"))

    # ================= COMPOSITE =================
    comp = cfg["w_trend"]*trend + cfg["w_mom"]*mom + cfg["w_loc"]*loc
    df["Composite"] = comp

    # ================= REGIME GATE (trend vs range) =================
    # The composite is a trend-momentum read; it only has an edge when the stock is
    # actually TRENDING. In a range it buys tops / shorts bottoms. So scale the score
    # by trend-quality -> ranging stocks collapse toward 0 (no-trade).
    df["ADX"] = adx(df)
    df["ER"] = efficiency_ratio(C, 30)
    er_f  = np.clip((df.ER  - 0.20) / 0.20, 0, 1)   # 0 at ER<=0.20 , 1 at ER>=0.40
    adx_f = np.clip((df.ADX - 15.0) / 15.0, 0, 1)   # 0 at ADX<=15 , 1 at ADX>=30
    regime_factor = 0.5 * er_f + 0.5 * adx_f
    df["RegimeFactor"] = regime_factor
    df["Regime"] = np.where(regime_factor >= 0.6, "TREND",
                   np.where(regime_factor <= 0.3, "RANGE", "WEAK"))
    trade = comp * regime_factor                    # GATED score -> drives bands/trades
    df["TradeScore"] = trade

    def band(x):
        if pd.isna(x): return "n/a"
        if x >= 60: return "STRONG CALL"
        if x >= 25: return "tempered call"
        if x > -25: return "no-trade"
        if x > -60: return "mild put"
        return "STRONG PUT"
    df["Band"] = trade.apply(band)

    # ================= EXIT =================
    N = trade.apply(lambda x: 3.0 if x >= 60 else 2.0 if x >= 25 else
                              2.5 if x <= -60 else 2.0 if x <= -25 else np.nan)
    long_line  = C.rolling(22).max() - N * A
    short_line = C.rolling(22).min() + N * A
    df["ExitLine"] = np.where(trade > 0, long_line, np.where(trade < 0, short_line, np.nan))
    df["FLIP"] = (d_trend <= 0) & div_confirmed_bear
    stop_hit = ((trade > 0) & (C < df.ExitLine)) | ((trade < 0) & (C > df.ExitLine))
    df["ExitSignal"] = df["FLIP"] | stop_hit

    # attach rule detail
    df = df.join(out.add_prefix("T_")).join(m.add_prefix("M_")).join(L.add_prefix("L_"))
    return df

# ----------------------------------------------------------------------------
def load_csv(path):
    d = pd.read_csv(path)
    d.columns = [c.capitalize() for c in d.columns]
    return d[["Open", "High", "Low", "Close", "Volume"]]

def market_for(ticker):
    """Auto-pick calibration from ticker suffix (.NS/.BO = India)."""
    return "INDIA" if ticker.upper().endswith((".NS", ".BO")) else "USA"

def fetch(ticker, period="3y", interval="1d", start=None, end=None):
    """Pull adjusted daily OHLCV via yfinance. US: 'AAPL'. India: 'TRENT.NS', 'POWERINDIA.NS'.
    Pass start/end ('YYYY-MM-DD') to pull a specific historical window instead of `period`."""
    import yfinance as yf
    kw = dict(start=start, end=end) if start else dict(period=period)
    d = yf.download(ticker, interval=interval, progress=False, auto_adjust=True, **kw)
    if d is None or d.empty:
        raise ValueError(f"no data returned for '{ticker}'")
    if isinstance(d.columns, pd.MultiIndex):        # yfinance>=0.2 returns MultiIndex
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()   # drop incomplete bars
    d.index.name = "Date"
    if len(d) < 220:
        print(f"WARNING: only {len(d)} bars for {ticker} - need ~200 for warmup; "
              "scores will be sparse. Try a longer period.")
    return d

def _synth(n=650, seed=7):
    """Synthetic tape: base -> strong uptrend -> blow-off top -> reversal down."""
    rng = np.random.default_rng(seed)
    drift = np.concatenate([np.full(150, 0.0003), np.full(250, 0.0022),
                            np.full(80, 0.004), np.full(170, -0.0018)])
    ret = drift + rng.normal(0, 0.014, n)
    close = 1000 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(rng.normal(0, 0.008, n)))
    low  = close * (1 - np.abs(rng.normal(0, 0.008, n)))
    openp = np.concatenate([[close[0]], close[:-1]])
    vol = rng.integers(2e5, 9e5, n) * (1 + 2*np.clip(drift, 0, None)*100)
    return pd.DataFrame(dict(Open=openp, High=high, Low=low, Close=close, Volume=vol))

if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    # usage:  python trend_model.py                -> synthetic smoke test
    #         python trend_model.py AAPL           -> fetch US ticker
    #         python trend_model.py TRENT.NS       -> fetch India ticker (auto market)
    #         python trend_model.py data.csv INDIA -> load CSV
    #         add trailing INDIA/USA to override market
    if not args:
        data, market, label = _synth(), "INDIA", "SYNTHETIC"
    else:
        src = args[0]
        override = args[1].upper() if len(args) > 1 and args[1].upper() in MARKETS else None
        if src.lower().endswith(".csv"):
            data, market, label = load_csv(src), override or "INDIA", src
        else:
            print(f"Fetching {src.upper()} ...")
            data, market, label = fetch(src), override or market_for(src), src.upper()

    res = run(data, market)

    v = res.dropna(subset=["Composite"])
    last = v.iloc[-1]
    print(f"\n=== MODEL v1: {label} ({market}) - {len(v)} scored bars ===")
    dt = f"  as of {last.name.date()}" if hasattr(last.name, "date") else ""
    print(f"Latest close {last.Close:,.1f}{dt}")
    print(f"  Trend {last.Trend:+6.1f} | Mom {last.Mom:+6.1f} | Loc {last.Loc:+6.1f}"
          f"  =>  raw Composite {last.Composite:+6.1f}")
    print(f"  Regime {last.Regime:6s} (ADX {last.ADX:.0f}, ER {last.ER:.2f}, factor {last.RegimeFactor:.2f})"
          f"  =>  TradeScore {last.TradeScore:+6.1f}  [{last.Band}]")
    print(f"  ExitLine {last.ExitLine:,.1f}   FLIP={bool(last.FLIP)}  ExitSignal={bool(last.ExitSignal)}")
    print(f"  MoveType: {last.MoveType:16s} Confidence: {last.Confidence:24s}"
          f" catalyst-share(40d): {last.CatContrib:.0%}")
    nc = int(v.Catalyst.sum())
    print(f"  catalyst bars detected in history: {nc} ({nc/len(v):.1%} of bars)")
    print("\nBand distribution over history:")
    print(v.Band.value_counts().to_string())
    print("\nFLIP / exit events (last 5):")
    ev = v[v.ExitSignal]
    print(ev[["Close","Trend","Mom","Loc","Composite","Band","FLIP"]].tail(5).to_string()
          if len(ev) else "  (none)")
    print("\nSample transitions (every ~80 bars):")
    print(v.iloc[::80][["Close","Trend","Mom","Loc","Composite","Band"]].round(1).to_string())
