"""Tactical asset allocation model for Indian markets.

Signals used to adjust equity/debt/gold weights monthly:
  1. Nifty PE ratio        — valuation signal (expensive → reduce equity)
  2. ERP (Equity Risk Premium) — Earnings yield vs. 10Y G-Sec yield
  3. Nifty momentum trend — 200-DMA crossover (risk-on / risk-off)
  4. Gold momentum trend  — 50-DMA crossover (safe-haven demand)

Institutional-grade mode (institutional_grade=True) upgrades all signals
and adds two income-basis signals validated by correlation analysis:

  Signal                Weight  Basis
  ──────────────────────────────────────────────────────────────────────
  Dual momentum (DMA)   0.45    Strongest 3m predictor (r≈+0.30 MOM100)
  ERP                   0.35    Best validated valuation signal
  DY_GSec_Spread        0.15    Income vs bond spread signal (r≈−0.30 MOM100 3m)
  VIX direction         0.10    Fear regime filter
  PE percentile         0.05    Near-zero standalone correlation; kept minimal
  DY_Percentile         —       Informational only; overlaps with DY_GSec_Spread

  New signals (v3):
    DY_Percentile  — rolling 60-month percentile of Nifty dividend yield.
                     High % = market cheap on income basis; applies with 1m lag.
    DY_GSec_Spread — G-Sec yield minus dividend yield. Historical avg ≈ 4.5%.
                     > 5.5%: bonds strongly winning (−10% equity)
                     4.5–5.5%: bonds mildly winning (−5% equity)
                     < 3.5%: equity attractive on yield (+5% equity)
                     Applies with 1m lag (slow-burn signal, strongest at 2–3m).

Output: a dict of asset-class weights that sum to 1.0.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import requests

import numpy as np
import pandas as pd

# ── Cache configuration ────────────────────────────────────────────────────────
_CACHE_DIR      = Path(__file__).resolve().parents[1] / "data" / "cache"
_CACHE_MAX_DAYS = 30   # treat parquet as stale after this many days


# ══════════════════════════════════════════════════════════════════════════════
# STANDARD SIGNAL FUNCTIONS  (used by default mode; kept unchanged)
# ══════════════════════════════════════════════════════════════════════════════

# Nifty trailing PE bands (historically calibrated for NSE)
PE_CHEAP   = 18.0   # below → bullish
PE_FAIR    = 24.0   # between cheap & fair → neutral
PE_RICH    = 30.0   # above → bearish

# ERP bands (earnings yield − 10Y G-Sec yield), in percentage points
ERP_POSITIVE = 1.0  # above → equity attractive
ERP_NEGATIVE = 0.0  # below → equity expensive vs bonds

# DY_Percentile bands (rolling 60m percentile of Nifty dividend yield)
DY_PCT_ATTRACTIVE = 60.0   # above → market cheap on income basis → +equity
DY_PCT_EXPENSIVE  = 30.0   # below → yield compressed → −equity

# DY_GSec_Spread bands (G-Sec yield − Dividend yield), in % p.a.
# Historical average spread: ~4.5%
DY_SPREAD_BONDS_STRONG = 5.5   # above → bonds strongly winning → −10% equity
DY_SPREAD_BONDS_MILD   = 4.5   # above → bonds mildly winning  → −5% equity
DY_SPREAD_EQUITY       = 3.5   # below → equity attractive on yield → +5% equity

# ── Macro regime base allocations ─────────────────────────────────────────────
# Set before signal fine-tuning; indexed by detect_regime() return value.
REGIME_BASES: dict[str, dict[str, float]] = {
    # Data-driven from etf_regime_analysis: every equity ETF negative in GOLDILOCKS;
    # Gold +40.1% ann (Sharpe 1.69) — flip to gold-dominant allocation.
    "GOLDILOCKS":  {"equity": 0.20, "debt": 0.30, "gold": 0.50},
    # REFLATION = India's dominant bull regime (71% of months); MOM100 +25.6% ann here.
    "REFLATION":   {"equity": 0.70, "debt": 0.15, "gold": 0.15},
    "STAGFLATION": {"equity": 0.20, "debt": 0.35, "gold": 0.45},  # worst case
    "DEFLATION":   {"equity": 0.30, "debt": 0.50, "gold": 0.20},  # recession / falling prices
    "UNKNOWN":     {"equity": 0.60, "debt": 0.30, "gold": 0.10},  # fallback (no macro data)
}

REGIME_DESCRIPTIONS: dict[str, str] = {
    "GOLDILOCKS":  "earnings improving, inflation falling — growth without inflation",
    "REFLATION":   "earnings improving, inflation rising — growth with inflation",
    "STAGFLATION": "earnings deteriorating, inflation rising — worst case",
    "DEFLATION":   "earnings deteriorating, inflation falling — recession risk",
    "UNKNOWN":     "insufficient macro data for regime classification",
}

# ── Debt instrument split by regime ───────────────────────────────────────────
# (liquid_fraction, gilt_fraction) — must sum to 1.0
# Logic: gilts benefit from rate cuts; liquid funds protect when rates rise.
REGIME_DEBT_SPLIT: dict[str, tuple[float, float]] = {
    "GOLDILOCKS":  (1.00, 0.00),   # rates may rise; avoid duration entirely
    "REFLATION":   (0.70, 0.30),   # growth + inflation; mild rate risk
    "STAGFLATION": (0.30, 0.70),   # RBI will eventually cut; build gilt exposure
    "DEFLATION":   (0.10, 0.90),   # RBI cutting → gilts rally hard
    "UNKNOWN":     (0.60, 0.40),   # neutral fallback
}

# G-Sec direction shift: if rates are moving, tilt the split within debt bucket
_GSEC_DIRECTION_SHIFT = 0.10   # shift 10% between liquid ↔ gilt on rate signal

# Gilt proxy: if NIFTYGILT.NS unavailable, approximate monthly return from yield change
# Modified duration of a 10Y gilt index ≈ 7.5 years
GILT_PROXY_DURATION = 7.5


def _pe_score(nifty_pe: float) -> int:
    """Score Nifty PE: cheap=+1, fair=0, rich=-1."""
    if nifty_pe < PE_CHEAP:
        return 1
    elif nifty_pe > PE_RICH:
        return -1
    return 0


def _erp_zscore(
    earnings_yield_pct: float,
    gsec_yield_pct: float,
    pe_history: pd.Series | None,
    gsec_history: pd.Series | None,
) -> float:
    """Continuous ERP signal: z-score of (earnings_yield - gsec_yield) vs 60m history.

    Captures *change in relative attractiveness* rather than absolute level.
    Positive z → equity historically cheap vs bonds → bullish.
    Returns a float in [-1.0, +1.0]; falls back to binary if history is short.
    """
    current_erp = earnings_yield_pct - gsec_yield_pct

    if pe_history is not None and gsec_history is not None:
        ey_hist = (100.0 / pe_history).replace([np.inf, -np.inf], np.nan)
        aligned = pd.concat([ey_hist, gsec_history], axis=1, join="inner").dropna()
        if len(aligned) >= 6:
            erp_hist = aligned.iloc[:, 0] - aligned.iloc[:, 1]
            recent   = erp_hist.iloc[-36:]    # walk-forward: 36m beats 60m (7/9 folds)
            std      = recent.std()
            if std > 0:
                z = (current_erp - recent.mean()) / std
                return float(np.clip(z, -1.0, 1.0))

    # Fallback: original binary signal
    if current_erp > ERP_POSITIVE:
        return 1.0
    elif current_erp < ERP_NEGATIVE:
        return -1.0
    return 0.0


def _momentum_score(price_series: pd.Series, window: int = 200) -> int:
    """Score momentum via price vs. N-day simple moving average.

    Price above SMA → trend bullish (+1), below → bearish (-1).
    Requires at least `window` data points; returns 0 otherwise.
    """
    if len(price_series) < window:
        return 0
    sma  = price_series.rolling(window).mean().iloc[-1]
    last = price_series.iloc[-1]
    if last > sma:
        return 1
    elif last < sma:
        return -1
    return 0


def _gold_trend_score(gold_series: pd.Series, window: int = 50) -> int:
    """Score gold trend via 50-day SMA crossover.

    Gold above SMA → safe-haven demand rising → trim equity, add gold.
    Returns -1 (risk-off: add gold), 0 (neutral), +1 (risk-on: less gold).
    """
    if len(gold_series) < window:
        return 0
    sma  = gold_series.rolling(window).mean().iloc[-1]
    last = gold_series.iloc[-1]
    # Gold above SMA is bearish for equities (risk-off), so invert sign
    if last > sma:
        return -1
    elif last < sma:
        return 1
    return 0


def _gold_momentum_score(gold_series: pd.Series) -> tuple[int, str]:
    """Count how many of 3 gold momentum conditions are met (GOLDILOCKS gate).

    Conditions checked against current daily gold prices:
      1. gold_price > 100-day SMA
      2. gold_price > 200-day SMA
      3. 3-month trailing return (≈63 trading days) > 0

    Returns (fires, label) where fires ∈ {0, 1, 2, 3}.

    Used inside _allocate_institutional() when macro_regime == GOLDILOCKS
    and the model's gold allocation is >= 0.40.  Tiers:
      3/3 BULLISH → keep gold = 0.50  (full GOLDILOCKS base)
      2/3 NEUTRAL → step to gold = 0.35, freed 15% → debt
      0-1 BEARISH → step to gold = 0.20, freed weight → +10% equity, +20% debt
    """
    if len(gold_series) < 10:
        return 0, "BEARISH (0/3: insufficient price history)"

    last    = float(gold_series.iloc[-1])
    fires   = 0
    details: list[str] = []

    # ── Condition 1: above 100-day SMA ───────────────────────────────────
    if len(gold_series) >= 100:
        sma100 = float(gold_series.rolling(100).mean().iloc[-1])
        if last > sma100:
            fires += 1
            details.append(f">{sma100:.0f}(100d✓)")
        else:
            details.append(f"<{sma100:.0f}(100d✗)")
    else:
        details.append("100d:n/a")

    # ── Condition 2: above 200-day SMA ───────────────────────────────────
    if len(gold_series) >= 200:
        sma200 = float(gold_series.rolling(200).mean().iloc[-1])
        if last > sma200:
            fires += 1
            details.append(f">{sma200:.0f}(200d✓)")
        else:
            details.append(f"<{sma200:.0f}(200d✗)")
    else:
        details.append("200d:n/a")

    # ── Condition 3: 3-month (≈63 trading days) return > 0 ───────────────
    lookback = min(63, len(gold_series) - 1)
    if lookback >= 20:
        ret_3m = float(gold_series.iloc[-1] / gold_series.iloc[-1 - lookback] - 1)
        if ret_3m > 0:
            fires += 1
            details.append(f"3m={ret_3m:+.1%}✓")
        else:
            details.append(f"3m={ret_3m:+.1%}✗")
    else:
        details.append("3m:n/a")

    tier  = "BULLISH" if fires >= 3 else "NEUTRAL" if fires == 2 else "BEARISH"
    label = f"{tier} ({fires}/3: {', '.join(details)})"
    return fires, label


# ══════════════════════════════════════════════════════════════════════════════
# DIVIDEND YIELD SIGNAL FUNCTIONS  (v3 additions, validated by correlation)
# ══════════════════════════════════════════════════════════════════════════════

def _dy_percentile_score(dy_history: pd.Series | None) -> tuple[int, float]:
    """Score rolling 60-month percentile of Nifty dividend yield.

    High DY percentile = dividend yield is historically elevated = market cheap
    on income basis.  Strongest at 2–3 month horizon (r≈+0.27 MOM100 3m).

    Args:
        dy_history: Monthly dividend yield series (pass previous month's values
                    to apply the recommended 1-month lag).

    Returns:
        (score in {-1, 0, +1}, percentile value 0–100 or NaN)
    """
    if dy_history is None or dy_history.dropna().empty:
        return 0, float('nan')
    recent = dy_history.dropna().iloc[-60:]
    if len(recent) < 6:
        return 0, float('nan')
    current_dy = recent.iloc[-1]
    pct = float((recent < current_dy).sum() / len(recent) * 100)
    if pct > DY_PCT_ATTRACTIVE:
        return 1, pct     # cheap on yield → favour equity
    elif pct < DY_PCT_EXPENSIVE:
        return -1, pct    # yield compressed → reduce equity
    return 0, pct


def _dy_spread_zscore(
    gsec_yield: float,
    div_yield: float,
    gsec_history: pd.Series | None,
    div_yield_history: pd.Series | None,
) -> tuple[float, str]:
    """Continuous DY-spread signal: z-score of (gsec - div_yield) vs 60m history.

    Higher spread → bonds winning → bearish for equity (z-score negated).
    Returns (equity_adjustment, label); adjustment ∈ [−0.075, +0.075].
    Falls back to binary thresholds if history is too short.
    """
    spread = gsec_yield - div_yield

    if gsec_history is not None and div_yield_history is not None:
        aligned = pd.concat([gsec_history, div_yield_history], axis=1, join="inner").dropna()
        if len(aligned) >= 6:
            spread_hist = aligned.iloc[:, 0] - aligned.iloc[:, 1]
            recent      = spread_hist.iloc[-36:]    # walk-forward: 36m beats 60m (7/9 folds)
            std         = recent.std()
            if std > 0:
                z      = (spread - recent.mean()) / std
                sig    = float(np.clip(-z, -1.0, 1.0))   # negate: high spread → bearish
                adj    = sig * 0.075
                dirn   = "bullish" if sig > 0.1 else "bearish" if sig < -0.1 else "neutral"
                label  = (
                    f"spread z={z:+.2f} ({spread:.2f}% vs 60m avg {recent.mean():.2f}%), "
                    f"signal={sig:+.2f} ({dirn}), adj={adj:+.1%}"
                )
                return adj, label

    # Fallback: original binary thresholds
    if spread > DY_SPREAD_BONDS_STRONG:
        return -0.10, (
            f"bonds strongly winning ({spread:.2f}% > {DY_SPREAD_BONDS_STRONG}%, −10% equity)"
        )
    elif spread > DY_SPREAD_BONDS_MILD:
        return -0.05, (
            f"bonds mildly winning ({spread:.2f}% > {DY_SPREAD_BONDS_MILD}%, −5% equity)"
        )
    elif spread < DY_SPREAD_EQUITY:
        return +0.05, (
            f"equity attractive on yield ({spread:.2f}% < {DY_SPREAD_EQUITY}%, +5% equity)"
        )
    return 0.0, f"neutral spread ({spread:.2f}%, near {DY_SPREAD_BONDS_MILD}% avg)"


# ══════════════════════════════════════════════════════════════════════════════
# DEBT SPLITTING  (v5 — liquid vs. gilt based on regime + rate direction)
# ══════════════════════════════════════════════════════════════════════════════

def gsec_yield_direction(gsec_history: pd.Series | None, lookback: int = 3) -> int:
    """Detect whether G-Sec yields are rising or falling over the last N months.

    A falling yield environment means the RBI is cutting or the market is
    anticipating cuts — conditions where long-duration gilts rally.

    Args:
        gsec_history: Monthly G-Sec 10Y yield series (chronological, % p.a.).
        lookback:     Number of months to compare (default 3).

    Returns:
        +1  yield rising  (rates going up  → favour short/liquid)
        -1  yield falling (rates going down → favour long/gilt)
         0  insufficient data or flat
    """
    if gsec_history is None:
        return 0
    clean = gsec_history.dropna()
    if len(clean) < lookback + 1:
        return 0
    change = clean.iloc[-1] - clean.iloc[-(lookback + 1)]
    if change > 0.05:     # more than 5bp rise over period
        return 1
    elif change < -0.05:  # more than 5bp fall
        return -1
    return 0


def split_debt(
    total_debt:    float,
    macro_regime:  str,
    gsec_history:  pd.Series | None = None,
) -> tuple[float, float, str]:
    """Split the total debt bucket into liquid and gilt sub-allocations.

    Step 1 — Regime base split from REGIME_DEBT_SPLIT.
    Step 2 — G-Sec yield direction adjustment (±10% shift within bucket):
               Falling rates → shift 10% more into gilt
               Rising rates  → shift 10% more into liquid
    Both fractions are clamped to [0, 1] and re-normalised to sum to 1.

    Args:
        total_debt:   Total debt weight (0–1) already determined by TacticalModel.
        macro_regime: Regime string from detect_regime().
        gsec_history: Monthly G-Sec yield series for direction detection.

    Returns:
        (liquid_weight, gilt_weight, explanation_string)
        liquid_weight + gilt_weight == total_debt (within floating-point tolerance)
    """
    liq_frac, glt_frac = REGIME_DEBT_SPLIT.get(
        macro_regime, REGIME_DEBT_SPLIT["UNKNOWN"]
    )

    # ── Rate-direction adjustment ──────────────────────────────────────────
    rate_dir = gsec_yield_direction(gsec_history)
    shift    = _GSEC_DIRECTION_SHIFT * rate_dir   # positive shift → move to liquid

    liq_frac = float(np.clip(liq_frac + shift, 0.0, 1.0))
    glt_frac = 1.0 - liq_frac                     # ensure they sum to 1

    liquid = round(total_debt * liq_frac, 4)
    gilt   = round(total_debt * glt_frac, 4)

    # Build explanation
    rate_label = {1: "rising (shift +10% to liquid)", -1: "falling (shift +10% to gilt)", 0: "flat"}
    expl = (
        f"Debt {total_debt:.1%} split: "
        f"Liquid {liquid:.1%} ({liq_frac:.0%})  "
        f"Gilt {gilt:.1%} ({glt_frac:.0%})  "
        f"[regime={macro_regime}, G-Sec {rate_label[rate_dir]}]"
    )
    return liquid, gilt, expl


def gilt_proxy_return(gsec_yield_now: float, gsec_yield_prev: float) -> float:
    """Approximate monthly gilt return from G-Sec yield change (duration proxy).

    When NIFTYGILT.NS is unavailable in yfinance, this provides a reasonable
    approximation of what a long-duration gilt fund would have returned.

    Formula: return ≈ −(Δyield) × modified_duration
    where modified_duration ≈ 7.5 years for a 10Y gilt index.

    Args:
        gsec_yield_now:  Current month G-Sec 10Y yield (% p.a.).
        gsec_yield_prev: Previous month G-Sec 10Y yield (% p.a.).

    Returns:
        Approximate monthly simple return as a decimal (e.g. 0.012 = +1.2%).
    """
    delta_yield = (gsec_yield_now - gsec_yield_prev) / 100.0   # convert % to decimal
    return -delta_yield * GILT_PROXY_DURATION


# ══════════════════════════════════════════════════════════════════════════════
# MACRO REGIME DETECTION  (v4 — pre-step before signal fine-tuning)
# ══════════════════════════════════════════════════════════════════════════════

def detect_regime(cpi_trend: float, earnings_growth_trend: float) -> tuple[str, str]:
    """Classify the current macro regime from two composite indicators.

    Uses the classic 2×2 Earnings/Inflation matrix:

        Earnings improving + Inflation falling → GOLDILOCKS
        Earnings improving + Inflation rising  → REFLATION
        Earnings falling   + Inflation rising  → STAGFLATION
        Earnings falling   + Inflation falling → DEFLATION

    Args:
        cpi_trend:              3-month absolute change in CPI index level.
                                Positive = inflation rising; negative = falling.
        earnings_growth_trend:  3-month change in Nifty earnings yield (100/PE).
                                Positive = earnings improving; negative = deteriorating.

    Returns:
        (regime_name, human_readable_explanation)
        regime_name is one of: "GOLDILOCKS", "REFLATION", "STAGFLATION", "DEFLATION"
    """
    earnings_up  = earnings_growth_trend > 0
    inflation_up = cpi_trend > 0

    if earnings_up and not inflation_up:
        name = "GOLDILOCKS"
    elif earnings_up and inflation_up:
        name = "REFLATION"
    elif not earnings_up and inflation_up:
        name = "STAGFLATION"
    else:
        name = "DEFLATION"

    # Build a human-readable explanation with the actual trigger values
    ey_dir  = f"earnings yield {'+' if earnings_growth_trend >= 0 else ''}{earnings_growth_trend:.2f}pp (3m)"
    cpi_dir = f"CPI {'+' if cpi_trend >= 0 else ''}{cpi_trend:.2f}pts (3m)"
    expl    = f"{REGIME_DESCRIPTIONS[name]}  [{ey_dir}, {cpi_dir}]"

    return name, expl


def _compute_regime_inputs(
    pe_history:   pd.Series | None,
    cpi_history:  pd.Series | None,
    gdp_history:  pd.Series | None = None,
    nifty_series: pd.Series | None = None,
) -> tuple[float, float]:
    """Derive the two scalar inputs for detect_regime() from historical series.

    Earnings growth trend — priority order (most to least reliable):
      1. India GDP per capita YoY growth % (FRED INGDPRPCPPTP, annual).
         Latest reading directly measures economic output growth.
         Positive → earnings_trend > 0 (economy expanding).
      2. Nifty 12-month price return (fallback if GDP unavailable).
         >+5% → trend = +return (growing), <0% → trend = −return (contracting),
         else 0 (neutral). Price leads earnings by ~6–9 months.
      3. Change in earnings yield 100/PE (last-resort fallback).
         Unreliable when PE moves due to multiple expansion vs actual earnings.

    CPI trend = 3-month absolute change in CPI index level.
      Positive means inflation is rising — stagflationary pressure.

    Args:
        pe_history:   Monthly Nifty PE ratio series.
        cpi_history:  Monthly CPI index level series.
        gdp_history:  Annual India GDP per capita YoY growth % (from fetch_gdp_growth).
        nifty_series: Daily Nifty 50 close prices (for 12m momentum fallback).

    Returns:
        (cpi_trend, earnings_growth_trend)
    """
    # ── Earnings trend (3-source priority) ────────────────────────────────────
    earnings_trend = 0.0

    if gdp_history is not None:
        gdp_clean = gdp_history.dropna()
        if len(gdp_clean) >= 1:
            # Latest annual GDP per capita growth — positive means economy expanding
            earnings_trend = float(gdp_clean.iloc[-1])

    elif nifty_series is not None:
        ns = nifty_series.dropna()
        if len(ns) >= 252:
            ret_12m = float(ns.iloc[-1] / ns.iloc[-252] - 1) * 100.0
            # Any positive return = expanding economy; negative = contracting
            # Use the return as the trend magnitude (not just +1/−1)
            earnings_trend = ret_12m

    elif pe_history is not None:
        pe_clean = pe_history.dropna()
        if len(pe_clean) >= 4:
            pe_now    = pe_clean.iloc[-1]
            pe_3m_ago = pe_clean.iloc[-4]
            if pe_now > 0 and pe_3m_ago > 0:
                earnings_trend = (100.0 / pe_now) - (100.0 / pe_3m_ago)

    # ── CPI trend ─────────────────────────────────────────────────────────────
    cpi_trend = 0.0
    if cpi_history is not None:
        cpi_clean = cpi_history.dropna()
        if len(cpi_clean) >= 4:
            cpi_trend = float(cpi_clean.iloc[-1] - cpi_clean.iloc[-4])

    return cpi_trend, earnings_trend


def fetch_cpi_monthly(start: str = "2013-01-01") -> pd.Series | None:
    """Fetch India CPI index from FRED (no API key required).

    Returns a monthly Series of CPI index levels, or None on failure.
    Used to supply cpi_history to TacticalSignals for regime detection.
    """
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDCPIALLMINMEI"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        # Read with date parsing via positional columns to avoid ArrowDtype issues
        df = pd.read_csv(io.StringIO(resp.text), header=0)
        dates  = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        s = pd.Series(values.values, index=dates, name="CPI").dropna()
        s = s[s.index >= pd.Timestamp(start)]
        s.index = s.index.to_period("M").to_timestamp("M")
        return s
    except Exception:
        return None


def fetch_rbi_repo_monthly(start: str = "2013-01-01") -> pd.Series | None:
    """Fetch RBI policy rate from FRED (OECD India central bank rate series).

    FRED series IRSTCB01INM156N — India central bank policy rate, monthly.
    Last observation typically lags by ~3 months; forward-filled for backtest use.

    Returns a monthly Series of repo rate % levels, or None on failure.
    """
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCB01INM156N"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        df     = pd.read_csv(io.StringIO(resp.text), header=0)
        dates  = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        s = pd.Series(values.values, index=dates, name="RBI_Repo").dropna()
        s = s[s.index >= pd.Timestamp(start)]
        s.index = s.index.to_period("M").to_timestamp("M")
        return s
    except Exception:
        return None


def fetch_gdp_growth(start: str = "2010-01-01") -> pd.Series | None:
    """Fetch India GDP annual growth from FRED (World Bank series).

    Primary:  MKTGDPINA646NWDB — India GDP (current USD, World Bank).
              Year-over-year % change is used as the earnings growth proxy.
              Positive latest reading → economy expanding → earnings_trend > 0.

    Returns a Series of YoY growth % (annual frequency), or None on failure.
    """
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MKTGDPINA646NWDB"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        if resp.status_code != 200 or len(resp.text) < 100:
            return None
        df     = pd.read_csv(io.StringIO(resp.text), header=0)
        dates  = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        s = pd.Series(values.values, index=dates, name="GDP").dropna()
        s = s[s.index >= pd.Timestamp(start)]
        growth = s.pct_change() * 100.0   # year-over-year % growth
        growth.name = "GDP_Growth_YoY"
        return growth.dropna()
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# INSTITUTIONAL-GRADE SIGNAL FUNCTIONS  (improvement 1–4)
# ══════════════════════════════════════════════════════════════════════════════

# ── Improvement 1 & 2: Dynamic PE bands with smooth allocation ────────────────

def _pe_percentile(current_pe: float, pe_history: pd.Series) -> float:
    """Compute percentile rank of current PE within the last 60 months of history.

    Returns a value in [0, 100]:
      0   = current PE is the lowest ever seen in the window (buy signal)
      100 = current PE is the highest ever seen (caution signal)

    Falls back to a rough absolute-PE estimate if history is too short.
    """
    recent = pe_history.dropna().iloc[-60:]
    if len(recent) < 6:
        # Not enough history — map absolute PE to a rough percentile
        if current_pe < 18:
            return 20.0
        elif current_pe > 30:
            return 80.0
        return 50.0
    rank = float((recent < current_pe).sum() / len(recent) * 100)
    return rank


def _smooth_equity_weight(pe_percentile: float) -> float:
    """Linearly interpolate equity weight from PE percentile.

    pe_percentile = 0   → equity = 0.80 (historically cheap, max allocation)
    pe_percentile = 100 → equity = 0.40 (historically rich, min allocation)

    Clamped to [0.30, 0.80] as hard rails.
    """
    equity = 0.80 - (pe_percentile / 100.0) * 0.40
    return float(np.clip(equity, 0.30, 0.80))


# ── Improvement 3: Dual momentum confirmation ─────────────────────────────────

def _dual_momentum_score(price_series: pd.Series) -> int:
    """Require 2-of-3 momentum signals to agree before confirming a trend.

    Signal 1: price > 100-day SMA
    Signal 2: price > 200-day SMA
    Signal 3: 3-month (≈63 trading days) return > 0

    Returns +1 if ≥2 signals bullish, -1 if ≥2 signals bearish, 0 if split.
    Needs at least 200 data points; returns 0 otherwise.
    """
    if len(price_series) < 200:
        return 0

    last   = price_series.iloc[-1]
    sma100 = price_series.rolling(100).mean().iloc[-1]
    sma200 = price_series.rolling(200).mean().iloc[-1]

    # 3-month return (63 trading days, or whatever history is available)
    lookback = min(63, len(price_series) - 1)
    ret_3m   = (last / price_series.iloc[-(lookback + 1)] - 1) if lookback > 0 else 0.0

    bullish = int(last > sma100) + int(last > sma200) + int(ret_3m > 0)

    if bullish >= 2:
        return 1
    elif bullish <= 1:   # i.e. ≥2 bearish
        return -1
    return 0


def _momentum_with_breadth(
    price_series: pd.Series,
    breadth_pct:  float | None = None,
) -> tuple[int, int, bool]:
    """Apply Nifty 50 breadth as a momentum quality filter.

    When breadth_pct is available, overrides the dual-momentum result with a
    2-D rule (Nifty vs 200d SMA × breadth threshold):

      Nifty above 200d SMA AND breadth > 0.60  → +1  (confirmed broad bull)
      Nifty above 200d SMA AND breadth < 0.40  →  0  (narrow rally — caution)
      Nifty below 200d SMA AND breadth < 0.30  → -1  (confirmed broad bear)
      Nifty below 200d SMA AND breadth > 0.50  →  0  (broad support — not full bear)
      otherwise                                →  0

    Falls back to _dual_momentum_score() when breadth_pct is None.

    Returns
    -------
    (filtered_score, raw_score, changed)
        filtered_score : int   — score after breadth filter  {-1, 0, +1}
        raw_score      : int   — dual-momentum score without breadth
        changed        : bool  — True if breadth altered the raw score
    """
    raw = _dual_momentum_score(price_series)

    if breadth_pct is None:
        return raw, raw, False

    if len(price_series) < 200:
        return 0, 0, False

    last   = float(price_series.iloc[-1])
    sma200 = float(price_series.rolling(200).mean().iloc[-1])
    above  = last > sma200

    if above and breadth_pct > 0.60:
        filtered = +1
    elif above and breadth_pct < 0.40:
        filtered = 0
    elif not above and breadth_pct < 0.30:
        filtered = -1
    elif not above and breadth_pct > 0.50:
        filtered = 0
    else:
        filtered = 0

    return filtered, raw, (filtered != raw)


# ── Improvement 4: Volatility regime filter ───────────────────────────────────

# ── Shared price-fetch utility ─────────────────────────────────────────────────

def fetch_price_series(
    ticker:     str,
    start:      str  = "2013-01-01",
    retries:    int  = 3,
    base_delay: float = 2.0,
) -> pd.Series:
    """Fetch daily close prices for *ticker* with retry + local cache fallback.

    Strategy:
      1. Try yfinance with exponential backoff (2s → 4s → 8s between attempts).
      2. On success, write result to data/cache/<safe_ticker>_daily.parquet.
      3. If all retries fail, load from cache if it exists and is < 30 days old.
      4. If cache is missing or stale, raise a clear error directing the user
         to run data/fetch_all.py.

    Args:
        ticker:     yfinance ticker string (e.g. "^NSEI", "GOLDBEES.NS").
        start:      Earliest date to fetch (ISO format).
        retries:    Number of attempts before falling back to cache.
        base_delay: Initial wait in seconds; doubles on each retry.

    Returns:
        pd.Series of daily close prices with DatetimeIndex.

    Raises:
        RuntimeError: If yfinance fails and no usable cache exists.
    """
    import yfinance as yf

    safe   = ticker.replace("^", "").replace(".", "_")
    cache  = _CACHE_DIR / f"{safe}_daily.parquet"

    # ── 1. Try yfinance with exponential backoff ───────────────────────────
    delay = base_delay
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(ticker, start=start, auto_adjust=True, progress=False)
            if raw.empty:
                raise ValueError(f"yfinance returned empty DataFrame for {ticker}")
            close = raw["Close"].squeeze().dropna()
            close.name = ticker
            # ── 2. Persist to cache ────────────────────────────────────────
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            close.to_frame().to_parquet(cache)
            return close
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(delay)
                delay *= 2   # exponential backoff: 2s → 4s → 8s

    # ── 3. Fall back to local cache ────────────────────────────────────────
    if cache.exists():
        age_days = (time.time() - cache.stat().st_mtime) / 86_400
        if age_days <= _CACHE_MAX_DAYS:
            df = pd.read_parquet(cache)
            close = df.iloc[:, 0].dropna()
            close.name = ticker
            print(
                f"  ⚠ {ticker}: yfinance failed ({last_exc}); "
                f"loaded cache ({age_days:.0f}d old)."
            )
            return close
        # Cache exists but is stale
        raise RuntimeError(
            f"Cannot fetch {ticker} — yfinance failed and cache is "
            f"{age_days:.0f} days old (limit: {_CACHE_MAX_DAYS}d). "
            f"Run data/fetch_all.py to refresh."
        )

    # ── 4. No cache at all ─────────────────────────────────────────────────
    raise RuntimeError(
        f"Cannot fetch {ticker} — yfinance failed ({last_exc}) and "
        f"no local cache found at {cache}. "
        f"Run data/fetch_all.py first to pre-populate the cache."
    )


def fetch_current_vix() -> float | None:
    """Fetch the latest India VIX reading, with retry and cache fallback.

    Returns the most recent daily close value, or None if unavailable.
    """
    try:
        close = fetch_price_series("^INDIAVIX", retries=3)
        return float(close.dropna().iloc[-1])
    except Exception:
        return None


def _vix_equity_trim(equity: float, vix_value: float | None) -> tuple[float, str]:
    """Apply volatility regime filter to the equity weight.

    VIX > 25 → trim equity by 10%  (high fear)
    VIX > 20 → trim equity by  5%  (elevated fear)
    VIX ≤ 20 → no trim              (normal)

    Returns:
        (adjusted_equity, human-readable vix_signal label)
    """
    if vix_value is None:
        return equity, "unavailable"
    if vix_value > 25:
        return equity * 0.90, f"high ({vix_value:.1f} > 25, −10% equity)"
    elif vix_value > 20:
        return equity * 0.95, f"elevated ({vix_value:.1f} > 20, −5% equity)"
    return equity, f"normal ({vix_value:.1f} ≤ 20)"


def _vix_zscore_signal(
    vix_history: pd.Series | None,
    lookback:    int = 12,
) -> tuple[int, float]:
    """Replace directional VIX flag with rolling 12m z-score.

    vix_z > 1.5   → score = -1  (fear spike, risk-off)
    vix_z < -0.5  → score = +1  (complacency, risk-on)
    otherwise     → score =  0

    Returns (score ∈ {-1, 0, +1}, raw z-score value).
    Falls back to (0, nan) if history is insufficient.
    """
    if vix_history is None or len(vix_history.dropna()) < lookback + 1:
        return 0, float("nan")
    clean   = vix_history.dropna()
    recent  = clean.iloc[-lookback:]
    current = clean.iloc[-1]
    std     = recent.std()
    if std <= 0:
        return 0, float("nan")
    z = float((current - recent.mean()) / std)
    if z > 1.5:
        return -1, z
    elif z < -0.5:
        return +1, z
    return 0, z


def _yield_curve_signal(
    gsec_yield: float,
    rbi_repo:   float | None,
) -> tuple[int, str]:
    """Score yield curve steepness: India 10Y minus RBI Repo rate.

    spread > 1.50%  → score = +1  (steep curve — healthy credit conditions)
    spread < 0.50%  → score = -1  (flat/inverted — financial stress)
    otherwise       → score =  0

    Returns (score ∈ {-1, 0, +1}, human-readable label).
    Falls back to (0, 'unavailable') when repo rate is missing.
    """
    if rbi_repo is None:
        return 0, "unavailable (no repo rate data)"
    spread = gsec_yield - rbi_repo
    if spread > 1.50:
        return +1, f"steep ({spread:.2f}% > 1.50% — healthy)"
    return 0, f"not steep ({spread:.2f}% ≤ 1.50%)"


# ══════════════════════════════════════════════════════════════════════════════
# SPEC 03 — EXTERNAL OVERLAYS: DXY + BRENT  (only fire in REFLATION)
# ══════════════════════════════════════════════════════════════════════════════

def _dxy_overlay(
    dxy_monthly:  pd.Series | None,
    macro_regime: str,
) -> tuple[float, str]:
    """USDINR z-score overlay: reduce equity during rupee-stress REFLATION months.

    Input series: USDINR monthly close (rupees per USD — higher = weaker rupee).
    Source: INR=X via yfinance, inverted (1/close) in loaders.py.

    Multiplier table (REFLATION only):
      z > 1.5   → 0.65  (sharp rupee weakening — attenuate ~35%)
      z > 0.5   → 0.80  (moderate rupee stress — attenuate ~20%)
      z ≤ 0.5   → 1.00  (no adjustment)

    Returns (multiplier ∈ {0.65, 0.80, 1.00}, human-readable label).
    """
    if macro_regime != "REFLATION":
        return 1.0, "USDINR: inactive (not REFLATION)"
    if dxy_monthly is None or len(dxy_monthly) < 14:
        return 1.0, "USDINR: inactive (insufficient data)"

    returns = dxy_monthly.pct_change().dropna()
    if len(returns) < 13:
        return 1.0, "USDINR: inactive (insufficient return history)"

    # Rolling 12m window EXCLUDING current month → no lookahead
    window = returns.iloc[-13:-1]
    mu, sigma = window.mean(), window.std()
    if sigma <= 0:
        return 1.0, "USDINR: inactive (zero volatility)"

    z = float((returns.iloc[-1] - mu) / sigma)
    if z > 1.5:
        return 0.65, f"USDINR z={z:.2f} > 1.5 → 0.65x (sharp rupee weakening)"
    elif z > 0.5:
        return 0.80, f"USDINR z={z:.2f} > 0.5 → 0.80x (moderate rupee stress)"
    return 1.00, f"USDINR z={z:.2f} ≤ 0.5 → no adjustment"


def _brent_overlay(
    brent_daily:  pd.Series | None,
    macro_regime: str,
) -> tuple[float, str]:
    """Brent 200d SMA overlay: reduce equity when crude sustains above trend.

    Binary gate: simpler than z-score (weaker signal per correlation analysis).
      Above 200d SMA → 0.90x  (reduce equity ~10%)
      At or below    → 1.00   (no adjustment)

    Returns (multiplier ∈ {0.90, 1.00}, human-readable label).
    """
    if macro_regime != "REFLATION":
        return 1.0, "Brent: inactive (not REFLATION)"
    if brent_daily is None or len(brent_daily) < 200:
        return 1.0, "Brent: inactive (insufficient data)"

    current = float(brent_daily.iloc[-1])
    sma200  = float(brent_daily.iloc[-200:].mean())
    if current > sma200:
        return 0.90, f"Brent ${current:.1f} > 200d SMA ${sma200:.1f} → 0.90x"
    return 1.00, f"Brent ${current:.1f} ≤ 200d SMA ${sma200:.1f} → no adjustment"


# ══════════════════════════════════════════════════════════════════════════════
# RISK PARITY UTILITIES  (v6 — inverse-volatility weight tilt)
# ══════════════════════════════════════════════════════════════════════════════

def _load_monthly_returns(tickers: dict[str, str]) -> dict[str, pd.Series]:
    """Load daily prices from cache, resample to month-end, return monthly returns.

    Args:
        tickers: {label: ticker_string}  e.g. {"equity": "^NSEI", "gold": "GOLDBEES.NS"}

    Returns:
        {label: monthly_return_series}  — only labels with a readable cache file.
    """
    returns: dict[str, pd.Series] = {}
    for label, ticker in tickers.items():
        safe  = ticker.replace("^", "").replace(".", "_")
        cache = _CACHE_DIR / f"{safe}_daily.parquet"
        if not cache.exists():
            continue
        try:
            df      = pd.read_parquet(cache)
            close   = df.iloc[:, 0].dropna()
            monthly = close.resample("ME").last().dropna()
            ret     = monthly.pct_change().dropna()
            ret.name = label
            returns[label] = ret
        except Exception:
            continue
    return returns


def _compute_risk_parity_blend(
    signal_weights:  dict[str, float],
    tickers:         dict[str, str],
    blend:           float = 0.30,
    lookback_months: int   = 12,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Blend signal weights with inverse-volatility (risk parity) weights.

    For each asset class with available cache data:
      1. Compute rolling annualised volatility over the last `lookback_months`.
      2. Derive inverse-vol weight (IV) and normalise across all assets.
      3. Blend: blended = (1 − blend) × signal_weight + blend × iv_weight.
      4. Normalise blended weights to 1.0.

    Assets without cache data keep their signal weight unchanged in the blend.

    Args:
        signal_weights:  {asset: weight} from the signal-based allocation.
        tickers:         {asset: yfinance_ticker} for cache lookup.
        blend:           Fraction to allocate to RP side (default 0.30 = 30%).
        lookback_months: Months of monthly returns for vol estimate.

    Returns:
        (vols, rp_weights, blended_weights)
        vols:            {asset: annualised_vol_%}   — only covered assets
        rp_weights:      {asset: inverse-vol weight} — full set, fallback for missing
        blended_weights: {asset: final blended weight} — sums to 1.0
    """
    monthly_returns = _load_monthly_returns(tickers)

    # ── Step 1: compute annualised vol per asset ───────────────────────────────
    vols: dict[str, float] = {}
    for label, ret_series in monthly_returns.items():
        if label not in signal_weights:
            continue
        if len(ret_series) >= lookback_months:
            recent = ret_series.iloc[-lookback_months:]
            ann_vol = float(recent.std() * np.sqrt(12) * 100)   # in %
            if ann_vol > 0:
                vols[label] = ann_vol

    # ── Step 2: inverse-vol weights (only for assets with vol data) ───────────
    covered   = set(vols)
    uncovered = set(signal_weights) - covered

    if covered:
        inv_vols  = {a: 1.0 / vols[a] for a in covered}
        total_iv  = sum(inv_vols.values())
        # Normalise so covered RP weights share the same total weight as covered signals
        covered_signal_total = sum(signal_weights[a] for a in covered)
        rp_covered = {a: (iv / total_iv) * covered_signal_total for a, iv in inv_vols.items()}
    else:
        rp_covered = {}

    # Uncovered assets: keep signal weight in RP column too (no tilt available)
    rp_weights = {**rp_covered, **{a: signal_weights[a] for a in uncovered}}

    # ── Step 3: blend and re-normalise ────────────────────────────────────────
    blended_raw = {
        a: (1.0 - blend) * signal_weights[a] + blend * rp_weights[a]
        for a in signal_weights
    }
    total_blended = sum(blended_raw.values())
    blended_weights = {a: w / total_blended for a, w in blended_raw.items()} if total_blended > 0 else signal_weights.copy()

    return vols, rp_weights, blended_weights


# ══════════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AllocationBounds:
    """Min/max weight constraints per asset class (values in 0–1 range)."""
    equity_min: float = 0.10
    equity_max: float = 0.80
    debt_min:   float = 0.10
    debt_max:   float = 0.70
    gold_min:   float = 0.05
    gold_max:   float = 0.60   # raised from 0.30 — GOLDILOCKS base is now gold=0.50


@dataclass
class TacticalSignals:
    """Container for all raw inputs consumed by TacticalModel.

    Standard fields (required for both modes):
        nifty_pe        — trailing Nifty 50 PE ratio
        gsec_yield_pct  — 10-year G-Sec yield in %
        nifty_series    — daily Nifty 50 close prices (pd.Series)
        gold_series     — daily gold price (pd.Series)

    Institutional-grade fields (required when institutional_grade=True):
        pe_history        — monthly historical Nifty PE series for percentile calc
        vix_value         — current India VIX reading (fetch via fetch_current_vix())
        div_yield_pct     — current Nifty 50 dividend yield in % p.a.
                            Pass previous month's value to apply 1-month lag.
        div_yield_history — monthly historical Nifty 50 dividend yield series
                            (60+ months ideal for DY_Percentile rolling window).
                            Pass series ending at previous month-end for 1m lag.
    """
    nifty_pe:           float
    gsec_yield_pct:     float
    nifty_series:       pd.Series
    gold_series:        pd.Series
    nifty_eps:          float | None      = None   # optional ERP override
    # ── institutional-grade extras ────────────────────────────────────────────
    pe_history:         pd.Series | None  = None   # historical monthly PE (60+ months ideal)
    vix_value:          float | None      = None   # latest India VIX close
    div_yield_pct:      float | None      = None   # Nifty 50 dividend yield % (prev month)
    div_yield_history:  pd.Series | None  = None   # historical monthly DY (60+ months)
    cpi_history:        pd.Series | None  = None   # monthly CPI index level (for regime)
    gsec_history:       pd.Series | None  = None   # monthly G-Sec 10Y yield series (for debt split)
    gdp_history:        pd.Series | None  = None   # annual India GDP per capita YoY growth % (primary earnings proxy)
    vix_history:        pd.Series | None  = None   # monthly India VIX close (for 12m rolling z-score)
    rbi_repo_pct:       float | None      = None   # RBI repo rate % (for yield curve signal)
    # ── Spec 03 overlay inputs ────────────────────────────────────────────────
    dxy_monthly:        pd.Series | None  = None   # monthly DXY close (for DXY z-score overlay)
    brent_daily:        pd.Series | None  = None   # daily Brent crude close (for 200d SMA overlay)
    # ── Spec 05 breadth input ─────────────────────────────────────────────────
    breadth_pct:        float | None      = None   # fraction of Nifty 50 stocks above 200d SMA [0,1]


@dataclass
class AllocationResult:
    """Output of TacticalModel.allocate()."""
    equity:    float
    debt:      float
    gold:      float
    composite_score:   int
    signal_breakdown:  dict             = field(default_factory=dict)
    regime:            Literal['bullish', 'neutral', 'bearish'] = 'neutral'
    # ── institutional-grade extras ────────────────────────────────────────────
    vix_signal:        str | None            = None   # human-readable VIX regime label
    pe_percentile:     float | None          = None   # 0–100 percentile rank of current PE
    dy_percentile:     float | None          = None   # 0–100 rolling 60m DY percentile rank
    dy_gsec_spread:    float | None          = None   # G-Sec yield − dividend yield (% p.a.)
    dy_signal:         str | None            = None   # human-readable DY spread interpretation
    # ── macro regime (v4) ─────────────────────────────────────────────────────
    macro_regime:      str | None            = None   # GOLDILOCKS|REFLATION|STAGFLATION|DEFLATION
    regime_explanation: str | None           = None   # what triggered the regime
    regime_base:       dict[str, float] | None = None # base alloc before signal fine-tuning
    # ── debt split (v5) ───────────────────────────────────────────────────────
    liquid_weight:     float | None          = None   # LIQUIDBEES.NS sub-weight
    gilt_weight:       float | None          = None   # NIFTYGILT.NS sub-weight
    debt_split_note:   str | None            = None   # explanation of the split
    # ── risk parity tilt (v6) ─────────────────────────────────────────────────
    signal_weights_pre_rp: dict[str, float] | None = None   # before RP blend
    asset_vols:            dict[str, float] | None = None   # 12m annualised vol %
    rp_weights:            dict[str, float] | None = None   # inverse-vol weights
    # ── gold momentum filter (v7) ─────────────────────────────────────────────
    gold_momentum_signal:  str | None            = None   # BULLISH/NEUTRAL/BEARISH (X/3)
    # ── Spec 02 signals (v8) ──────────────────────────────────────────────────
    vix_zscore:            float | None          = None   # raw 12m VIX z-score value
    yield_curve_score:     int | None            = None   # -1 / 0 / +1
    yield_curve_signal:    str | None            = None   # human-readable label
    # ── Spec 03 overlays (v9) ─────────────────────────────────────────────────
    dxy_overlay_mult:      float | None          = None   # 0.65 / 0.80 / 1.00
    brent_overlay_mult:    float | None          = None   # 0.90 / 1.00
    overlay_combined:      float | None          = None   # dxy × brent, floored at 0.55
    overlay_note:          str | None            = None   # human-readable combined label
    # ── Spec 05 breadth filter (v10) ──────────────────────────────────────────
    breadth_pct:           float | None          = None   # fraction of N50 stocks above 200d SMA
    breadth_changed_mom:   bool                  = False  # True if breadth altered momentum score
    momentum_raw:          int | None            = None   # dual-momentum score before breadth filter

    def as_dict(self) -> dict[str, float]:
        """Return asset-class weights including debt sub-allocations.

        Keys: equity, debt, gold, liquid (LIQUIDBEES.NS), gilt (NIFTYGILT.NS).
        liquid + gilt == debt (within floating-point tolerance).
        If debt split was not computed, liquid/gilt keys are absent.
        """
        d: dict[str, float] = {'equity': self.equity, 'debt': self.debt, 'gold': self.gold}
        if self.liquid_weight is not None:
            d['liquid'] = self.liquid_weight
        if self.gilt_weight is not None:
            d['gilt'] = self.gilt_weight
        return d

    def __str__(self) -> str:
        sep = "─" * 58
        lines = [sep]

        # ── Macro regime block ────────────────────────────────────────────
        if self.macro_regime:
            rb = self.regime_base or {}
            lines += [
                f"  Macro Regime : {self.macro_regime}",
                f"  Explanation  : {self.regime_explanation}",
                f"  Regime base  : "
                f"Eq {rb.get('equity', 0):.0%}  "
                f"Dbt {rb.get('debt', 0):.0%}  "
                f"Gld {rb.get('gold', 0):.0%}",
                sep,
            ]

        # ── Final allocation ──────────────────────────────────────────────
        lines += [
            f"  Signal regime: {self.regime.upper()}  |  Score: {self.composite_score:+d}",
            f"  After signals: Eq {self.equity:.1%}  Dbt {self.debt:.1%}  Gld {self.gold:.1%}",
        ]
        if self.liquid_weight is not None and self.gilt_weight is not None:
            lines.append(
                f"  Debt breakdown:  Liquid (LIQUIDBEES) {self.liquid_weight:.1%}"
                f"  +  Gilt (NIFTYGILT) {self.gilt_weight:.1%}"
            )
        lines.append(sep)

        # ── Signal breakdown ──────────────────────────────────────────────
        lines.append(f"  Signals: {self.signal_breakdown}")
        if self.pe_percentile is not None:
            lines.append(f"  PE pct        : {self.pe_percentile:.1f}th percentile")
        if self.dy_percentile is not None and not np.isnan(self.dy_percentile):
            cheap_fair = (
                "cheap" if self.dy_percentile > DY_PCT_ATTRACTIVE
                else "expensive" if self.dy_percentile < DY_PCT_EXPENSIVE
                else "fair"
            )
            lines.append(
                f"  DY_Percentile : {self.dy_percentile:.1f}th pct  "
                f"(market {cheap_fair} on yield basis)"
            )
        if self.dy_gsec_spread is not None:
            bond_eq = (
                "bonds winning" if self.dy_gsec_spread > DY_SPREAD_BONDS_MILD
                else "equity attractive" if self.dy_gsec_spread < DY_SPREAD_EQUITY
                else "near neutral"
            )
            lines.append(
                f"  DY_GSec_Spread: {self.dy_gsec_spread:.2f}% vs 4.5% avg  ({bond_eq})"
            )
        if self.vix_signal:
            lines.append(f"  VIX           : {self.vix_signal}")
        if self.gold_momentum_signal:
            lines.append(f"  Gold momentum : {self.gold_momentum_signal}")
        if self.debt_split_note:
            lines.append(f"  Debt split    : {self.debt_split_note}")

        # ── Risk parity tilt block ─────────────────────────────────────────
        if self.rp_weights and self.signal_weights_pre_rp and self.asset_vols:
            lines.append(sep)
            lines.append("  Risk Parity Tilt (15% weight, 12m rolling vol):")
            hdr = f"    {'Asset':<8}  {'Signal':>7}  {'RP Wt':>7}  {'Vol 12m':>8}  {'Blended':>8}"
            lines.append(hdr)
            for asset in ("equity", "debt", "gold"):
                sig = self.signal_weights_pre_rp.get(asset)
                rp  = self.rp_weights.get(asset)
                vol = self.asset_vols.get(asset)
                blended_w = getattr(self, asset)   # final weight already on result
                sig_s = f"{sig:.1%}" if sig is not None else "  n/a"
                rp_s  = f"{rp:.1%}"  if rp  is not None else "  n/a"
                vol_s = f"{vol:.1f}%" if vol is not None else "  n/a"
                lines.append(
                    f"    {asset.capitalize():<8}  {sig_s:>7}  {rp_s:>7}  {vol_s:>8}  {blended_w:.1%}"
                )

        lines.append(sep)
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# TACTICAL MODEL
# ══════════════════════════════════════════════════════════════════════════════

class TacticalModel:
    """Monthly tactical asset allocator for Indian markets.

    Two modes controlled by the `institutional_grade` flag:

    institutional_grade=False (default — backward-compatible):
        Combines four binary signals into a composite score and maps it to
        equity / debt / gold weights via fixed steps from a 60/30/10 base.

    institutional_grade=True:
        Upgrade 1 — Dynamic PE bands: rolling 60-month percentile rank.
        Upgrade 2 — Smooth allocation: equity weight linearly interpolated
                    from PE percentile (0.80 at cheapest → 0.40 at richest).
        Upgrade 3 — Dual momentum: 2-of-3 signals (100DMA, 200DMA, 3M return).
        Upgrade 4 — Volatility filter: India VIX > 20/25 trims equity 5/10%.

    Usage::

        # Standard
        model = TacticalModel()
        result = model.allocate(signals)

        # Institutional grade
        model = TacticalModel(institutional_grade=True)
        signals.pe_history = historical_monthly_pe_series
        signals.vix_value  = fetch_current_vix()
        result = model.allocate(signals)
        print(result)
    """

    # Base (neutral) weights — used by standard mode
    BASE_EQUITY = 0.60
    BASE_DEBT   = 0.30
    BASE_GOLD   = 0.10

    # Weight shift per composite score point — standard mode only
    EQUITY_STEP = 0.05
    DEBT_STEP   = 0.04
    GOLD_STEP   = 0.01

    # Months that qualify for each non-monthly frequency
    _QUARTERLY_MONTHS   = {3, 6, 9, 12}   # March, June, September, December
    _HALFYEARLY_MONTHS  = {3, 9}           # March, September

    def __init__(
        self,
        bounds:               AllocationBounds | None = None,
        institutional_grade:  bool                   = False,
        rebalance_frequency:  str                    = "monthly",
    ):
        """
        Args:
            bounds:               Weight constraints per asset class.
            institutional_grade:  Enable the four institutional-grade signal upgrades.
            rebalance_frequency:  How often to apply the model's target weights.
                                  "monthly"     — every month-end (default)
                                  "quarterly"   — March/June/September/December only
                                  "half-yearly" — March/September only
                                  Emergency override: any frequency will still rebalance
                                  immediately if any weight drifts more than 10%.
        """
        if rebalance_frequency not in ("monthly", "quarterly", "half-yearly"):
            raise ValueError(
                f"Invalid rebalance_frequency '{rebalance_frequency}'. "
                "Choose 'monthly', 'quarterly', or 'half-yearly'."
            )
        self.bounds               = bounds or AllocationBounds()
        self.institutional_grade  = institutional_grade
        self.rebalance_frequency  = rebalance_frequency

    # ── Public API ─────────────────────────────────────────────────────────────

    def allocate(self, signals: TacticalSignals) -> AllocationResult:
        """Compute tactical weights from current market signals.

        Routes to institutional or standard allocation path based on the
        `institutional_grade` flag set at construction time.

        Args:
            signals: TacticalSignals with at minimum the four standard fields.
                     For institutional_grade=True, also populate pe_history
                     and vix_value.

        Returns:
            AllocationResult with weights summing to 1.0.
        """
        if self.institutional_grade:
            return self._allocate_institutional(signals)
        return self._allocate_standard(signals)

    def describe(self) -> str:
        """Return a human-readable description of the active model logic."""
        mode = "institutional-grade" if self.institutional_grade else "standard"
        base = (
            f"TacticalModel ({mode}) — monthly rebalancing for Indian markets.\n"
        )
        if self.institutional_grade:
            return base + (
                "Step 0 — Macro regime (v6): earnings proxy = FRED GDP growth (primary),\n"
                "  Nifty 12m momentum (fallback), 1/PE change (last resort).\n"
                "  Bases: GOLDILOCKS 65/25/10 | REFLATION 60/20/20 | "
                "STAGFLATION 20/35/45 | DEFLATION 30/50/20.\n"
                "Step 1–5 — Signal fine-tuning on top of regime base:\n"
                "  Momentum 0.45 (±7%) | ERP 0.35 (±4%) | "
                "DY_Spread 0.15 (−10/−5/0/+5%) | VIX 0.10 | PE 0.05.\n"
                "  DY_Percentile is informational only — no equity adjustment.\n"
                "Step 6 — VIX trim: >20 → −5%, >25 → −10% equity.\n"
                "Step 7 — Gold trend fine-tunes from regime gold base (±2%).\n"
                "Step 10 — Risk parity tilt: 85% signal + 15% inverse-vol."
            )
        return base + (
            "Signals: Nifty PE (fixed bands), ERP, Nifty 200-DMA, Gold 50-DMA.\n"
            f"Base weights — Equity: {self.BASE_EQUITY:.0%}, "
            f"Debt: {self.BASE_DEBT:.0%}, Gold: {self.BASE_GOLD:.0%}.\n"
            f"Step size per score point — Equity: ±{self.EQUITY_STEP:.0%}, "
            f"Debt: ±{self.DEBT_STEP:.0%}, Gold: ±{self.GOLD_STEP:.0%}."
        )

    def should_rebalance(
        self,
        current_date:    pd.Timestamp,
        last_rebal_date: pd.Timestamp | None,
        current_weights: dict[str, float],
        target_weights:  dict[str, float],
        drift_threshold: float = 0.10,
    ) -> tuple[bool, str]:
        """Decide whether to rebalance this month given frequency and drift.

        Logic (evaluated in order):
          1. Emergency override — rebalance immediately if ANY asset class has
             drifted more than `drift_threshold` (default 10%) from target,
             regardless of the scheduled frequency.
          2. Scheduled rebalance — rebalance if this month falls within the
             frequency window (monthly=always, quarterly=MJSD, half-yearly=MS).
          3. Otherwise hold — return (False, "none").

        Args:
            current_date:    Month-end date being evaluated.
            last_rebal_date: Date of the most recent rebalance (None = first run).
            current_weights: Drifted weights after market moves this month.
            target_weights:  What the model wants weights to be.
            drift_threshold: Max allowed drift before emergency override fires.

        Returns:
            (should_rebal: bool, reason: str)
            reason is one of "scheduled" | "drift_breach" | "none".
        """
        # ── Emergency override: drift > threshold on any asset class ────────
        for key in target_weights:
            drift = abs(current_weights.get(key, 0.0) - target_weights[key])
            if drift > drift_threshold:
                return True, "drift_breach"

        # ── Scheduled window check ───────────────────────────────────────────
        month = current_date.month

        if self.rebalance_frequency == "monthly":
            return True, "scheduled"

        if self.rebalance_frequency == "quarterly":
            if month in self._QUARTERLY_MONTHS:
                return True, "scheduled"
            return False, "none"

        if self.rebalance_frequency == "half-yearly":
            if month in self._HALFYEARLY_MONTHS:
                return True, "scheduled"
            return False, "none"

        return False, "none"   # unreachable, but safe fallback

    # ── Standard allocation path (unchanged logic) ─────────────────────────────

    def _allocate_standard(self, signals: TacticalSignals) -> AllocationResult:
        """Original composite-score allocation — unchanged from v1."""
        breakdown = self._score_signals(signals)
        composite = int(round(sum(breakdown.values())))   # ERP is float; keep composite as int

        equity, debt, gold = self._weights_from_score(composite)
        equity, debt, gold = self._clamp_and_normalise(equity, debt, gold)
        regime = self._classify_regime(composite)

        return AllocationResult(
            equity=round(equity, 4),
            debt=round(debt, 4),
            gold=round(gold, 4),
            composite_score=composite,
            signal_breakdown=breakdown,
            regime=regime,
        )

    def _score_signals(self, s: TacticalSignals) -> dict[str, int]:
        earnings_yield = (100.0 / s.nifty_pe) if s.nifty_pe else 0.0
        return {
            'pe':       _pe_score(s.nifty_pe),
            'erp':      _erp_zscore(earnings_yield, s.gsec_yield_pct, s.pe_history, None),
            'momentum': _momentum_score(s.nifty_series),
            'gold':     _gold_trend_score(s.gold_series),
        }

    def _weights_from_score(self, score: int) -> tuple[float, float, float]:
        equity = self.BASE_EQUITY + score * self.EQUITY_STEP
        debt   = self.BASE_DEBT   - score * self.DEBT_STEP
        gold   = self.BASE_GOLD   - score * self.GOLD_STEP
        return equity, debt, gold

    def _clamp_and_normalise(
        self, equity: float, debt: float, gold: float
    ) -> tuple[float, float, float]:
        b      = self.bounds
        equity = np.clip(equity, b.equity_min, b.equity_max)
        debt   = np.clip(debt,   b.debt_min,   b.debt_max)
        gold   = np.clip(gold,   b.gold_min,   b.gold_max)
        total  = equity + debt + gold
        return equity / total, debt / total, gold / total

    @staticmethod
    def _classify_regime(score: int) -> Literal['bullish', 'neutral', 'bearish']:
        if score >= 2:
            return 'bullish'
        elif score <= -2:
            return 'bearish'
        return 'neutral'

    # ── Institutional-grade allocation path ────────────────────────────────────

    def _allocate_institutional(self, signals: TacticalSignals) -> AllocationResult:
        """Institutional-grade allocation with regime detection pre-step (v4).

        Flow:
          0. Macro regime detection → sets base allocation (equity/debt/gold)
          1. PE percentile → minor nudge on top of regime equity base  (weight 0.05)
          2. ERP adjustment                                             (weight 0.35, ±4%)
          3. Dual momentum confirmation                                 (weight 0.45, ±7%)
          4. DY_Percentile — computed for reporting only; no equity adj (informational)
          5. DY_GSec_Spread — income signal                            (weight 0.15, −10/−5/0/+5%)
          6. Clamp equity; VIX trim                                    (weight 0.10)
          7. Gold trend fine-tunes gold from regime gold base
          8. Clamp + normalise to 1.0
          10. Risk parity tilt: 85% signal + 15% inverse-vol
        """
        # ── 0. Macro regime → base allocation ────────────────────────────────
        cpi_trend, earnings_trend = _compute_regime_inputs(
            signals.pe_history,
            signals.cpi_history,
            gdp_history  = signals.gdp_history,
            nifty_series = signals.nifty_series,
        )
        # Regime requires at least CPI; GDP or Nifty provides earnings trend
        has_cpi      = signals.cpi_history is not None
        has_earnings = (
            signals.gdp_history  is not None
            or signals.nifty_series is not None
            or signals.pe_history  is not None
        )
        if has_cpi and has_earnings:
            macro_regime, regime_exp = detect_regime(cpi_trend, earnings_trend)
        else:
            macro_regime, regime_exp = "UNKNOWN", REGIME_DESCRIPTIONS["UNKNOWN"]
        rb = REGIME_BASES[macro_regime]

        # ── 1. PE percentile: computed for reporting only — no equity adjustment
        # Spec 06 decision: PE removed from signal weights (redistributed to ERP/Momentum).
        pe_hist = signals.pe_history if signals.pe_history is not None else pd.Series(dtype=float)
        pe_pct  = _pe_percentile(signals.nifty_pe, pe_hist)
        equity  = rb["equity"]   # regime base; no PE nudge

        # ── 2. ERP adjustment, weight 38% (±5.2%) — continuous z-score ───────
        # Scaled up from 29%→38%: new magnitude = 0.04 × (38/29) ≈ 0.052
        earnings_yield = (100.0 / signals.nifty_pe) if signals.nifty_pe else 0.0
        erp_sig = _erp_zscore(
            earnings_yield, signals.gsec_yield_pct,
            signals.pe_history, signals.gsec_history,
        )
        equity += erp_sig * 0.052

        # ── 3. Dual momentum confirmation, weight 45% (±8.5%) ───────────────
        # Scaled up from 37%→45%: new magnitude = 0.07 × (45/37) ≈ 0.085
        # Breadth filter (Spec 05) applied when breadth_pct is available.
        mom_sig, mom_raw, breadth_changed = _momentum_with_breadth(
            signals.nifty_series, signals.breadth_pct
        )
        equity += mom_sig * 0.085

        # ── 4. DY_Percentile: informational only ──────────────────────────────
        dy_pct_score, dy_pct_val = _dy_percentile_score(signals.div_yield_history)

        # ── 5. DY_GSec_Spread: removed (Spec 06 decision) ────────────────────
        # Signal scored negative in 96.8% of months — structurally bearish in
        # India where G-Sec yield > dividend yield. Redistributed to ERP/Momentum.
        dy_spread_adj   = 0.0
        dy_spread_label = "removed (Spec 06)"
        dy_spread_val: float | None = (
            round(signals.gsec_yield_pct - signals.div_yield_pct, 2)
            if signals.div_yield_pct is not None else None
        )
        dy_spread_sig = 0.0

        # ── 5b. Yield curve: spread = India10Y - RBI Repo, weight 9% (±4%) ──
        yc_sig, yc_label = _yield_curve_signal(signals.gsec_yield_pct, signals.rbi_repo_pct)
        equity += yc_sig * 0.04

        # ── 6. Clamp then VIX z-score trim ───────────────────────────────────
        equity = float(np.clip(equity, self.bounds.equity_min, self.bounds.equity_max))
        # VIX z-score signal: replaces old direction flag in composite; trim kept on absolute level
        vix_z_sig, vix_z_val = _vix_zscore_signal(signals.vix_history)
        equity, vix_label = _vix_equity_trim(equity, signals.vix_value)

        # ── 7. Gold trend + GOLDILOCKS momentum filter ───────────────────────
        # Step A: base gold allocation via 50-day SMA crossover (±2%)
        gold_sig = _gold_trend_score(signals.gold_series)
        gold_raw = rb["gold"] - gold_sig * 0.02    # regime base ± gold signal
        gold     = float(np.clip(gold_raw, self.bounds.gold_min, self.bounds.gold_max))

        # Step B: GOLDILOCKS gold momentum filter.
        # When the model allocates >= 40% to gold in GOLDILOCKS, verify that
        # gold's own price trend supports the allocation.  If momentum is
        # weakening, step down gold and redirect the freed weight to debt
        # (neutral) or equity + debt (bearish).
        # This prevents locking in 50% gold during GOLDILOCKS months when
        # gold itself is rolling over — the key risk identified in DEBUG 5.
        gold_mom_fires = 0
        gold_mom_label = "N/A (not GOLDILOCKS or gold < 40%)"
        gold_mom_tier  = "N/A"

        if macro_regime == "GOLDILOCKS" and gold >= 0.40:
            gold_mom_fires, gold_mom_label = _gold_momentum_score(signals.gold_series)
            if gold_mom_fires >= 3:
                gold_mom_tier = "BULLISH"
                # All 3 signals firing — keep full 50% gold allocation
            elif gold_mom_fires == 2:
                gold_mom_tier = "NEUTRAL"
                # 2 of 3 — step down to 35%; freed 15% flows to debt
                gold = 0.35
            else:
                gold_mom_tier = "BEARISH"
                # 0 or 1 — step down to 20%; 10% to equity, 20% to debt
                gold   = 0.20
                equity = float(np.clip(
                    equity + 0.10,
                    self.bounds.equity_min,
                    self.bounds.equity_max,
                ))

        debt = float(np.clip(1.0 - equity - gold, self.bounds.debt_min, self.bounds.debt_max))

        # ── 8. Normalise to 1.0 ──────────────────────────────────────────────
        equity, debt, gold = self._clamp_and_normalise(equity, debt, gold)

        # ── 8.5. External overlay: DXY (REFLATION only) ──────────────────────
        # Brent 200d SMA overlay removed: data showed Nifty returns +1.74%/mo
        # when Brent is above 200d SMA vs +1.14% below — wrong-directional signal.
        dxy_mult, dxy_note = _dxy_overlay(signals.dxy_monthly, macro_regime)
        brent_mult = 1.0   # kept for AllocationResult field compatibility
        combined_mult = max(dxy_mult, 0.55)
        if combined_mult < 1.0:
            equity_pre_ov = equity
            equity = equity * combined_mult
            debt   = debt + (equity_pre_ov - equity)
            equity, debt, gold = self._clamp_and_normalise(equity, debt, gold)
        overlay_note = dxy_note

        # ── 9. Debt split: liquid vs. gilt ────────────────────────────────────
        liquid, gilt, debt_note = split_debt(debt, macro_regime, signals.gsec_history)

        # ── 10. Risk parity tilt: regime-dependent blend ─────────────────────
        # RP drag costs CAGR in bullish regimes — apply only where it matters.
        # GOLDILOCKS : 0%  (pure signal; RP pull-to-average hurts in bull runs)
        # REFLATION  : 10% (mild hedge; growth regime, slight inflation risk)
        # STAG/DEFL  : 15% (capital preservation matters; let RP dampen equity)
        _RP_TICKERS = {
            "equity": "^NSEI",
            "gold":   "GOLDBEES.NS",
            "debt":   "LIQUIDBEES.NS",   # use liquid as debt vol proxy
        }
        # FIX 4: GOLDILOCKS and REFLATION → pure signal, no RP drag
        # Only defensive regimes (STAGFLATION, DEFLATION) keep 15% RP blend
        _RP_BLEND_MAP = {"GOLDILOCKS": 0.0, "REFLATION": 0.0}
        rp_blend = _RP_BLEND_MAP.get(macro_regime, 0.15)

        signal_wts_pre_rp = {"equity": equity, "debt": debt, "gold": gold}
        _vols, _rp_wts, _blended = _compute_risk_parity_blend(
            signal_wts_pre_rp, _RP_TICKERS, blend=rp_blend, lookback_months=12
        )
        # Apply blended weights (re-normalised inside the function)
        equity = _blended["equity"]
        debt   = _blended["debt"]
        gold   = _blended["gold"]
        # Re-split debt after RP tilt (proportions unchanged, just rescale)
        liquid_frac = liquid / signal_wts_pre_rp["debt"] if signal_wts_pre_rp["debt"] > 0 else 0.5
        gilt_frac   = 1.0 - liquid_frac
        liquid = round(debt * liquid_frac, 4)
        gilt   = round(debt * gilt_frac,   4)

        # ── Weighted composite score for signal-regime label ─────────────────
        # Spec 06 weights (normalised to 100%):
        #   Momentum 45% | ERP 38% | VIX z-score 8% | YieldCurve 9%
        #   PE and DY Spread removed (Spec 06 ablation)
        composite_w = (
            0.45 * mom_sig
            + 0.38 * erp_sig
            + 0.08 * vix_z_sig
            + 0.09 * yc_sig
        )
        composite = round(composite_w * 2)
        regime    = self._classify_regime(composite)

        breakdown = {
            'pe_percentile':       round(pe_pct, 1),
            'erp':                 round(erp_sig, 3),
            'dual_momentum':       mom_sig,
            'dy_percentile':       round(dy_pct_val, 1) if not np.isnan(dy_pct_val) else None,
            'dy_gsec_spread':      dy_spread_val,
            'dy_spread_sig':       round(dy_spread_sig, 3),
            'gold':                gold_sig,
            'vix':                 round(signals.vix_value, 1) if signals.vix_value else None,
            'vix_zscore':          round(vix_z_val, 3) if not np.isnan(vix_z_val) else None,
            'vix_zscore_sig':      vix_z_sig,
            'yield_curve_sig':     yc_sig,
            'yield_curve_spread':  round(signals.gsec_yield_pct - signals.rbi_repo_pct, 3)
                                   if signals.rbi_repo_pct is not None else None,
            'gold_momentum_fires': gold_mom_fires,
            'gold_momentum_tier':  gold_mom_tier,
            'dxy_overlay_mult':    round(dxy_mult,   3),
            'brent_overlay_mult':  round(brent_mult, 3),
            'overlay_combined':    round(combined_mult, 3),
            'breadth_pct':         round(signals.breadth_pct, 3) if signals.breadth_pct is not None else None,
            'breadth_changed_mom': breadth_changed,
            'momentum_raw':        mom_raw,
        }

        return AllocationResult(
            equity=round(equity, 4),
            debt=round(debt, 4),
            gold=round(gold, 4),
            composite_score=composite,
            signal_breakdown=breakdown,
            regime=regime,
            vix_signal=vix_label,
            pe_percentile=round(pe_pct, 1),
            dy_percentile=round(dy_pct_val, 1) if not np.isnan(dy_pct_val) else None,
            dy_gsec_spread=dy_spread_val,
            dy_signal=dy_spread_label,
            macro_regime=macro_regime,
            regime_explanation=regime_exp,
            regime_base=rb,
            liquid_weight=liquid,
            gilt_weight=gilt,
            debt_split_note=debt_note,
            signal_weights_pre_rp=signal_wts_pre_rp if _vols else None,
            asset_vols=_vols if _vols else None,
            rp_weights=_rp_wts if _vols else None,
            gold_momentum_signal=gold_mom_label if macro_regime == "GOLDILOCKS" else None,
            vix_zscore=round(vix_z_val, 3) if not np.isnan(vix_z_val) else None,
            yield_curve_score=yc_sig,
            yield_curve_signal=yc_label,
            dxy_overlay_mult=round(dxy_mult,      3),
            brent_overlay_mult=round(brent_mult,  3),
            overlay_combined=round(combined_mult, 3),
            overlay_note=overlay_note,
            breadth_pct=round(signals.breadth_pct, 3) if signals.breadth_pct is not None else None,
            breadth_changed_mom=breadth_changed,
            momentum_raw=mom_raw,
        )


# ══════════════════════════════════════════════════════════════════════════════
# SMOKE TEST
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Fetching price data and macro inputs …")
    nifty_close = fetch_price_series("^NSEI")
    gold_close  = fetch_price_series("GOLDBEES.NS")
    vix         = fetch_current_vix()
    print(f"  India VIX (live): {vix:.2f}" if vix else "  India VIX: unavailable")

    # ── CPI from FRED (for regime detection) ──────────────────────────────
    print("  Fetching CPI from FRED …", end=" ", flush=True)
    cpi_history = fetch_cpi_monthly()
    if cpi_history is not None:
        print(f"{len(cpi_history)} months fetched")
    else:
        print("failed — regime will use earnings fallback")

    # ── India GDP growth from FRED (primary earnings proxy) ───────────────
    print("  Fetching India GDP growth from FRED …", end=" ", flush=True)
    gdp_history = fetch_gdp_growth()
    if gdp_history is not None:
        latest_gdp = gdp_history.iloc[-1]
        print(f"{len(gdp_history)} years fetched, latest={latest_gdp:.2f}% YoY")
    else:
        print("failed — will fall back to Nifty 12m momentum")

    # ── G-Sec monthly history from FRED (for debt-split direction) ────────
    print("  Fetching G-Sec yield from FRED …", end=" ", flush=True)
    try:
        _gsec_raw = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIRLTLT01STM",
            timeout=20,
        )
        _gsec_raw.raise_for_status()
        _gdf = pd.read_csv(io.StringIO(_gsec_raw.text), header=0)
        _dates = pd.to_datetime(_gdf.iloc[:, 0], errors="coerce")
        _vals  = pd.to_numeric(_gdf.iloc[:, 1], errors="coerce")
        gsec_history: pd.Series | None = pd.Series(
            _vals.values, index=_dates, name="GSec"
        ).dropna()
        gsec_history = gsec_history[gsec_history.index >= pd.Timestamp("2013-01-01")]
        gsec_history.index = gsec_history.index.to_period("M").to_timestamp("M")
        print(f"{len(gsec_history)} months fetched, latest={gsec_history.iloc[-1]:.2f}%")
    except Exception as _e:
        gsec_history = None
        print(f"failed ({_e}) — debt split will use regime only, no rate direction")

    # ── Synthetic monthly PE + DY history ────────────────────────────────
    # In the full backtest these come from NSE archives
    pe_history = pd.Series(
        [20, 21, 22, 23, 24, 23, 22, 25, 27, 28, 26, 24,
         22, 20, 19, 21, 23, 25, 26, 24, 23, 22, 24, 26,
         28, 30, 29, 27, 25, 24, 22, 21, 20, 22, 24, 26,
         25, 23, 22, 21, 23, 25, 27, 29, 30, 28, 26, 24,
         22, 23, 25, 27, 26, 24, 22, 20, 21, 23, 25, 27],
        index=pd.date_range(start="2019-01-31", periods=60, freq="ME"),
    )
    dy_history = pd.Series(
        [1.55, 1.52, 1.48, 1.45, 1.42, 1.40, 1.38, 1.35, 1.33, 1.31, 1.30, 1.32,
         1.60, 1.58, 1.55, 1.50, 1.47, 1.44, 1.42, 1.38, 1.35, 1.33, 1.30, 1.28,
         1.26, 1.24, 1.22, 1.20, 1.55, 1.60, 1.62, 1.58, 1.54, 1.50, 1.46, 1.42,
         1.38, 1.35, 1.32, 1.30, 1.28, 1.26, 1.24, 1.22, 1.20, 1.19, 1.18, 1.20,
         1.22, 1.24, 1.26, 1.28, 1.30, 1.27, 1.25, 1.23, 1.21, 1.20, 1.22, 1.24],
        index=pd.date_range(start="2019-01-31", periods=60, freq="ME"),
    )

    # ── Show current regime inputs ────────────────────────────────────────
    cpi_trend_now, earn_trend_now = _compute_regime_inputs(
        pe_history, cpi_history, gdp_history=gdp_history, nifty_series=nifty_close
    )
    _has_cpi      = cpi_history is not None
    _has_earnings = gdp_history is not None or nifty_close is not None or pe_history is not None
    if _has_cpi and _has_earnings:
        current_regime, current_regime_exp = detect_regime(cpi_trend_now, earn_trend_now)
    else:
        current_regime, current_regime_exp = "UNKNOWN", REGIME_DESCRIPTIONS["UNKNOWN"]
    print(f"\n  Earnings trend input : {earn_trend_now:+.2f} ({'GDP growth' if gdp_history is not None else 'Nifty 12m momentum' if nifty_close is not None else '1/PE change'})")
    print(f"  CPI trend input      : {cpi_trend_now:+.2f} (3m change in CPI level)")
    print(f"  Current macro regime : {current_regime}")
    print(f"  → {current_regime_exp}")

    # ── Base signal set (current market) ─────────────────────────────────
    signals = TacticalSignals(
        nifty_pe          = 21.8,      # approximate current Nifty 50 PE
        gsec_yield_pct    = 6.78,      # India 10Y G-Sec as of Mar 2026
        nifty_series      = nifty_close,
        gold_series       = gold_close,
        pe_history        = pe_history,
        vix_value         = vix,
        div_yield_pct     = 1.26,      # 1m-lagged DY from NSE archives
        div_yield_history = dy_history,
        cpi_history       = cpi_history,
        gsec_history      = gsec_history,
        gdp_history       = gdp_history,
    )

    model_ig = TacticalModel(institutional_grade=True)
    sep      = "═" * 60

    # ── 1. Current market — full report ──────────────────────────────────
    print(f"\n{sep}")
    print("  CURRENT MARKET  (institutional_grade=True, v4 regime)")
    print(sep)
    print(model_ig.allocate(signals))

    # ── 2. Standard mode (baseline) ──────────────────────────────────────
    print(f"\n{sep}")
    print("  STANDARD MODE  (institutional_grade=False, no regime)")
    print(sep)
    print(TacticalModel(institutional_grade=False).allocate(signals))

    # ── 3. Regime stress tests: force each of the 4 regimes ──────────────
    # Goldilocks: earnings up (PE falling), CPI falling
    # We override cpi_history with a falling series for this scenario
    cpi_falling = pd.Series(
        [130, 131, 132, 133, 133, 132, 131, 130, 129, 128],   # falling last 3m
        index=pd.date_range(start="2025-06-30", periods=10, freq="ME"),
    )
    pe_falling = pd.Series(
        [28, 27, 26, 25, 24],   # PE falling → earnings yield rising
        index=pd.date_range(start="2025-11-30", periods=5, freq="ME"),
    )

    scenario_configs = [
        ("GOLDILOCKS",  pe_falling,   cpi_falling),
        ("STAGFLATION", pe_history,   cpi_history),   # current: PE high, CPI rising
    ]
    for label, pe_h, cpi_h in scenario_configs:
        print(f"\n{sep}")
        print(f"  SCENARIO: {label}")
        print(sep)
        signals.pe_history  = pe_h
        signals.cpi_history = cpi_h
        print(model_ig.allocate(signals))

    # Restore
    signals.pe_history  = pe_history
    signals.cpi_history = cpi_history

    # ── 4. VIX stress (regime-aware) ─────────────────────────────────────
    print(f"\n{sep}")
    print("  VIX STRESS TEST  (VIX=27, current regime)")
    print(sep)
    signals.vix_value = 27.0
    print(model_ig.allocate(signals))
