"""
research/usdinr_vs_dxy.py
==========================
Spec 07 — USDINR vs DXY: Overlay Precision Test

Tests whether USDINR (direct rupee stress) is a more precise overlay
signal than DXY (G6 basket, no INR exposure) for Indian equity allocation.

Decision rule:
  USDINR Calmar > DXY Calmar by > 0.05  → replace DXY in tactical_model.py
  Difference < 0.05 either way           → keep DXY (simpler, globally understood)
  DXY Calmar > USDINR Calmar             → keep DXY confirmed
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yfinance as yf

import data.loaders as loaders
from allocation.full_backtest_comparison import (
    build_dataset,
    run_backtest,
    _cagr,
    _sharpe,
    _max_drawdown,
)

# ── cache path ────────────────────────────────────────────────────────────────
_USDINR_CACHE = ROOT / "data" / "raw" / "usdinr_monthly.parquet"
FETCH_START   = "2000-01-01"
FETCH_END     = "2026-03-31"


# ══════════════════════════════════════════════════════════════════════════════
# DATA — USDINR
# ══════════════════════════════════════════════════════════════════════════════

def load_usdinr_monthly() -> pd.Series:
    """Load USDINR monthly close (rupees per USD — higher = weaker INR).

    yfinance ticker INR=X gives USD per INR → invert to get conventional USDINR.
    Caches to data/raw/usdinr_monthly.parquet.
    """
    if _USDINR_CACHE.exists():
        df  = pd.read_parquet(_USDINR_CACHE)
        s   = df.iloc[:, 0].dropna()
        s.index = pd.to_datetime(s.index)
        print(f"  ✓ USDINR: {len(s)} months (from cache), "
              f"latest={s.iloc[-1]:.2f} ₹/USD")
        return s

    print("  Downloading INR=X from yfinance …")
    raw = yf.download(
        "INR=X", start=FETCH_START, end=FETCH_END,
        auto_adjust=True, progress=False,
    )
    if raw.empty:
        raise RuntimeError("INR=X download returned empty DataFrame")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)
    daily = raw["Close"].dropna()
    daily.index = pd.to_datetime(daily.index)

    # INR=X is already rupees per USD (conventional USDINR, ~84)
    # No inversion needed.
    usdinr_daily = daily.rename("USDINR")

    # Resample to month-end
    monthly = usdinr_daily.resample("ME").last().dropna()

    _USDINR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_frame().to_parquet(_USDINR_CACHE)
    print(f"  ✓ USDINR: {len(monthly)} months cached, "
          f"latest={monthly.iloc[-1]:.2f} ₹/USD")
    return monthly


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — CORRELATION COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def _zscore_fires(series: pd.Series, macro_regime: pd.Series) -> pd.Series:
    """Replicate DXY overlay z-score logic on any monthly series.

    Returns a boolean Series: True when z > 0.5 (overlay would fire).
    REFLATION months only; uses same 12m rolling window excluding current month.
    """
    rets = series.pct_change().dropna()
    fired = pd.Series(False, index=macro_regime.index)

    for date in macro_regime.index:
        if macro_regime.loc[date] != "REFLATION":
            continue
        if date not in rets.index:
            continue
        pos = rets.index.get_loc(date)
        if pos < 13:
            continue
        window = rets.iloc[pos - 13 : pos - 1]  # 12m excluding current
        mu, sigma = window.mean(), window.std()
        if sigma <= 0:
            continue
        z = (rets.iloc[pos] - mu) / sigma
        fired.loc[date] = z > 0.5

    return fired


def run_correlation_analysis(
    data:           dict,
    usdinr_monthly: pd.Series,
    regime_series:  pd.Series,         # macro_regime from a completed backtest run
) -> None:
    """Step 1: correlation comparison DXY vs USDINR vs Nifty."""

    monthly     = data["monthly"]
    dxy_monthly = data.get("dxy_monthly")

    # Align on backtest index
    nifty_ret = monthly["nsei_ret"].dropna()
    dates     = nifty_ret.index

    # DXY and USDINR monthly returns (aligned to backtest dates)
    def _monthly_ret(s: pd.Series) -> pd.Series:
        return s.pct_change().reindex(dates).dropna()

    dxy_ret    = _monthly_ret(dxy_monthly)    if dxy_monthly is not None else None
    usdinr_ret = _monthly_ret(usdinr_monthly)

    # ── Full-period correlations ───────────────────────────────────────────────
    common_idx = usdinr_ret.index.intersection(nifty_ret.index)
    nr  = nifty_ret.reindex(common_idx)
    ur  = usdinr_ret.reindex(common_idx)

    corr_usdinr_nifty = float(ur.corr(nr))
    corr_dxy_nifty    = float(dxy_ret.reindex(common_idx).corr(nr)) \
                        if dxy_ret is not None else float("nan")
    corr_dxy_usdinr   = float(dxy_ret.reindex(common_idx).corr(ur)) \
                        if dxy_ret is not None else float("nan")

    # ── Rolling 12m correlation stats ─────────────────────────────────────────
    def _rolling_corr(a: pd.Series, b: pd.Series, w: int = 12) -> pd.Series:
        combined = pd.concat([a, b], axis=1).dropna()
        return combined.iloc[:, 0].rolling(w).corr(combined.iloc[:, 1]).dropna()

    rc_dxy    = _rolling_corr(dxy_ret.reindex(common_idx), nr) \
                if dxy_ret is not None else pd.Series(dtype=float)
    rc_usdinr = _rolling_corr(ur, nr)

    # ── USDINR direction splits ────────────────────────────────────────────────
    # "up" = USDINR rose (rupee weakened = stress) vs "down" = rupee strengthened
    usdinr_up   = ur > 0
    nifty_in_up   = nr[usdinr_up].mean()
    nifty_in_down = nr[~usdinr_up].mean()

    # ── USDINR above its own 200d SMA (monthly proxy: 17m ≈ 200 trading days) ─
    usdinr_full = usdinr_monthly.reindex(dates, method="ffill")
    sma17 = usdinr_full.rolling(17).mean()
    above_sma_pct = float((usdinr_full > sma17).mean()) * 100

    # ── REFLATION-only correlations ────────────────────────────────────────────
    regime = regime_series.reindex(common_idx)
    refl   = regime == "REFLATION"
    nr_r   = nr[refl]
    ur_r   = ur[refl]

    corr_usdinr_nifty_refl = float(ur_r.corr(nr_r))
    corr_dxy_nifty_refl    = float(dxy_ret.reindex(common_idx)[refl].corr(nr_r)) \
                             if dxy_ret is not None else float("nan")

    # ── Print ──────────────────────────────────────────────────────────────────
    sep = "═" * 68
    print(f"\n{sep}")
    print("  STEP 1 — CORRELATION COMPARISON")
    print(sep)
    print(f"  {'Metric':<45} {'DXY':>8} {'USDINR':>8}")
    print(f"  {'─'*63}")
    print(f"  {'Corr vs Nifty (full period)':<45} {corr_dxy_nifty:>8.3f} {corr_usdinr_nifty:>8.3f}")
    print(f"  {'Corr vs Nifty (REFLATION only)':<45} {corr_dxy_nifty_refl:>8.3f} {corr_usdinr_nifty_refl:>8.3f}")
    if len(rc_dxy) and len(rc_usdinr):
        print(f"  {'Rolling 12m corr — mean':<45} {rc_dxy.mean():>8.3f} {rc_usdinr.mean():>8.3f}")
        print(f"  {'Rolling 12m corr — min':<45} {rc_dxy.min():>8.3f} {rc_usdinr.min():>8.3f}")
        print(f"  {'Rolling 12m corr — max':<45} {rc_dxy.max():>8.3f} {rc_usdinr.max():>8.3f}")
    print(f"  {'─'*63}")
    print(f"  DXY vs USDINR correlation (how similar): {corr_dxy_usdinr:.3f}")
    print(f"\n  USDINR direction splits (full period):")
    print(f"  {'─'*63}")
    print(f"  Avg Nifty return — USDINR up months   (rupee weaker) : "
          f"{nifty_in_up*100:+.2f}%/mo")
    print(f"  Avg Nifty return — USDINR down months (rupee stronger): "
          f"{nifty_in_down*100:+.2f}%/mo")
    n_up = int(usdinr_up.sum())
    print(f"  Months USDINR up: {n_up} / {len(usdinr_up)}  "
          f"({n_up/len(usdinr_up)*100:.1f}%)")
    print(f"  Months USDINR above 17m SMA: {above_sma_pct:.1f}%")
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — OVERLAY BACKTEST COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def _quick_metrics(df: pd.DataFrame) -> dict:
    """Compute CAGR, Sharpe, MaxDD, Calmar from backtest DataFrame."""
    r = df["ret"].dropna()
    cagr   = _cagr(r)
    sharpe = _sharpe(r)
    maxdd  = _max_drawdown(r)
    calmar = cagr / abs(maxdd) if maxdd != 0 else float("nan")
    return {
        "CAGR":   round(cagr   * 100, 2),
        "Sharpe": round(sharpe,        3),
        "MaxDD":  round(maxdd  * 100,  2),
        "Calmar": round(calmar,         2),
    }


def run_overlay_backtest(
    data:           dict,
    usdinr_monthly: pd.Series,
) -> tuple[pd.Series, dict, dict, dict]:
    """Step 2: run three backtest variants and compare.

    Returns (regime_series, metrics_no, metrics_dxy, metrics_inr).
    """
    # ── Variant A: no overlay ─────────────────────────────────────────────────
    data_no = {**data, "dxy_monthly": None}
    print("\n  Running backtest — no overlay …")
    df_no   = run_backtest("upgraded", data_no, frequency="monthly")
    m_no    = _quick_metrics(df_no)

    # ── Variant B: DXY overlay (canonical) ───────────────────────────────────
    print("  Running backtest — DXY overlay …")
    df_dxy  = run_backtest("upgraded", data,    frequency="monthly")
    m_dxy   = _quick_metrics(df_dxy)

    # ── Variant C: USDINR overlay (same z-score logic, different input) ───────
    # Pass USDINR as the dxy_monthly field — _dxy_overlay() is series-agnostic
    data_inr = {**data, "dxy_monthly": usdinr_monthly}
    print("  Running backtest — USDINR overlay …")
    df_inr  = run_backtest("upgraded", data_inr, frequency="monthly")
    m_inr   = _quick_metrics(df_inr)

    # Regime series from DXY run (representative, regime is overlay-independent)
    regime_s = df_dxy.set_index(df_dxy.index)["macro_regime"] \
               if "macro_regime" in df_dxy.columns else pd.Series(dtype=str)

    # ── Firing rates ──────────────────────────────────────────────────────────
    dxy_mon   = data.get("dxy_monthly")

    n_refl = int((regime_s == "REFLATION").sum()) if len(regime_s) else 89

    def _count_fires(df: pd.DataFrame) -> int:
        """Count months where the overlay actually fired (equity reduced)."""
        if "dxy_overlay" not in df.columns:
            return 0
        return int((df["dxy_overlay"].dropna() < 1.0).sum())

    fires_dxy = _count_fires(df_dxy)
    fires_inr = _count_fires(df_inr)

    # ── Print results ─────────────────────────────────────────────────────────
    sep = "═" * 68
    print(f"\n{sep}")
    print("  STEP 2 — OVERLAY BACKTEST COMPARISON  (monthly, Jan 2015–Mar 2026)")
    print(sep)
    hdr = f"  {'Metric':<10} │ {'no overlay':>12} │ {'DXY overlay':>12} │ {'USDINR overlay':>14}"
    print(hdr)
    print(f"  {'─'*10}─┼─{'─'*12}─┼─{'─'*12}─┼─{'─'*14}")
    for key, fmt in [("CAGR", "{:.2f}%"), ("Sharpe", "{:.3f}"),
                     ("MaxDD", "{:.2f}%"), ("Calmar", "{:.2f}")]:
        vno  = fmt.format(m_no[key])
        vdxy = fmt.format(m_dxy[key])
        vinr = fmt.format(m_inr[key])
        print(f"  {key:<10} │ {vno:>12} │ {vdxy:>12} │ {vinr:>14}")

    print(f"\n  OVERLAY FIRING (REFLATION months = {n_refl})")
    print(f"  {'─'*50}")
    print(f"  DXY    overlay fired: {fires_dxy:>3} months  "
          f"({fires_dxy/n_refl*100:.1f}% of REFLATION)")
    print(f"  USDINR overlay fired: {fires_inr:>3} months  "
          f"({fires_inr/n_refl*100:.1f}% of REFLATION)")

    # ── Decision rule ─────────────────────────────────────────────────────────
    diff = m_inr["Calmar"] - m_dxy["Calmar"]
    print(f"\n  DECISION")
    print(f"  {'─'*50}")
    print(f"  DXY    Calmar : {m_dxy['Calmar']:.2f}")
    print(f"  USDINR Calmar : {m_inr['Calmar']:.2f}")
    print(f"  Difference    : {diff:+.2f}  (USDINR minus DXY)")

    if diff > 0.05:
        verdict = (
            "✓ USDINR WINS — replace DXY with USDINR in tactical_model.py\n"
            "  (USDINR Calmar exceeds DXY by > 0.05)"
        )
    elif diff < -0.05:
        verdict = (
            "✓ DXY CONFIRMED — DXY beats USDINR by > 0.05 Calmar\n"
            "  Keep DXY overlay in tactical_model.py"
        )
    else:
        verdict = (
            "→ NO MEANINGFUL DIFFERENCE (|diff| < 0.05)\n"
            "  Keep DXY — simpler, globally understood, no material gain from switching"
        )
    print(f"\n  {verdict}")
    print(sep)
    return regime_s, m_no, m_dxy, m_inr


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 68)
    print("  SPEC 07 — USDINR vs DXY: OVERLAY PRECISION TEST")
    print("═" * 68)

    print("\n  Loading USDINR monthly …")
    usdinr = load_usdinr_monthly()

    print("\n  Building backtest dataset …")
    data = build_dataset()

    # Run backtests first (regime series needed for correlation analysis)
    regime_s, m_no, m_dxy, m_inr = run_overlay_backtest(data, usdinr)

    run_correlation_analysis(data, usdinr, regime_series=regime_s)
