"""model_debug.py — Full diagnostic script for the quant-lab tactical model.

DEBUG 1 — Signal Firing Audit
  % of months each signal fired bullish/neutral/bearish.
  Avg equity weight when each signal fired bullish vs bearish.
  Structural-bias flag if any signal fires bearish > 70% of months.

DEBUG 2 — Correlation vs Threshold Mismatch
  Raw indicator correlation (continuous value → forward return).
  Binary signal correlation  (−1/0/+1 → forward return).
  Flag signals where binarisation destroys more than 0.10 of Pearson r.

DEBUG 3 — Equity Return Attribution
  When equity_w > 40%: model equity return vs pure Nifty return.
  Tracks whether the equity-blending proxy (50% MOM100 + 50% Nifty) is
  consistently under- or over-performing the benchmark.

DEBUG 4 — Momentum Within Equity (conditional instrument switching)
  Bullish momentum  → MOM100.NS (momentum factor)
  Neutral momentum  → ^NSEI     (plain large-cap)
  Bearish momentum  → JUNIORBEES.NS (Nifty Next-50; lower-beta defensive equity)
  Compare CAGR / Sharpe vs single-proxy backtest.

DEBUG 5 — GOLDILOCKS Gold Sensitivity Test
  Runs full backtest 3× with gold_ret modified only in GOLDILOCKS months:
    Scenario A — Historical gold returns as-is (~+40% ann in GOLDILOCKS)
    Scenario B — Gold returns halved           (~+20% ann in GOLDILOCKS)
    Scenario C — Gold returns = Nifty return   (~+10% ann in GOLDILOCKS)
  Measures how much of the headline CAGR depends on gold alpha in GK regime.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_RAW_DIR, REPORTS_DIR
from allocation.tactical_model import (
    TacticalModel, TacticalSignals, AllocationResult,
    _compute_risk_parity_blend,
    fetch_cpi_monthly, fetch_gdp_growth,
    _dual_momentum_score, _erp_zscore, _pe_percentile,
    _dy_spread_zscore, _dy_percentile_score,
    _CACHE_DIR,
)
from allocation.full_backtest_comparison import (
    build_dataset, run_backtest, _build_upgraded_signals,
    _cagr, _sharpe, _max_drawdown,
    LIQUID_RET, CAPITAL,
)

# ── constants ─────────────────────────────────────────────────────────────────
START    = "2015-11-01"   # first month in backtest CSV
END      = "2026-03-31"
BIAS_THR = 0.70           # flag signal as structurally biased if bearish% > this

SEP      = "═" * 72
sep      = "─" * 72
REPORT_CSV = REPORTS_DIR / "csv" / "model_debug_report.csv"


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_or_rebuild_signal_panel(data: dict) -> pd.DataFrame:
    """Re-run the upgraded model for every month and capture per-signal data.

    Returns a DataFrame with one row per month containing:
      - All raw indicator values (continuous)
      - All binary signal values (−1 / 0 / +1)
      - Final allocation weights
      - Forward Nifty returns (1m, 2m, 3m ahead)
    """
    monthly    = data["monthly"]
    pe_full    = data["pe_series"]
    dy_series  = data["dy_series"]
    cpi_series = data["cpi_series"]
    gsec_full  = data["gsec_series"]
    gdp_series = data["gdp_series"]

    model = TacticalModel(institutional_grade=True, rebalance_frequency="monthly")

    records = []
    for date, row in monthly.iterrows():
        pe_hist = pe_full.loc[:date]
        sig = _build_upgraded_signals(
            row=row, date=date, pe_hist=pe_hist,
            dy_series=dy_series, cpi_series=cpi_series,
            gsec_series=gsec_full, gdp_series=gdp_series,
        )
        result = model.allocate(sig)
        bd = result.signal_breakdown   # {'pe_percentile', 'erp', 'dual_momentum', ...}

        # ── raw continuous indicators ──────────────────────────────────────
        pe_pct_raw   = float(bd.get("pe_percentile", 50))
        erp_raw      = float((100.0 / row["Nifty_PE"]) - row["GSec_Yield"])
        dy_spread_raw = float(row["GSec_Yield"] - row.get("Div_Yield", row["GSec_Yield"]))
        vix_raw      = float(row.get("vix_close", np.nan))

        # Nifty vs 200-SMA ratio (continuous momentum proxy)
        ns = row["nsei_daily"]
        if len(ns) >= 200:
            sma200       = ns.rolling(200).mean().iloc[-1]
            mom_raw      = float(ns.iloc[-1] / sma200 - 1)
        else:
            mom_raw      = float("nan")

        # DY percentile (continuous)
        _, dy_pct_val = _dy_percentile_score(sig.div_yield_history)

        # ── signals (ERP + DY_Spread now continuous floats ∈ [-1, +1]) ────
        erp_sig      = float(bd.get("erp",           0.0))   # z-score, was int
        mom_sig      = int(bd.get("dual_momentum", 0))
        dy_pct_sig   = int(bd.get("dy_percentile", 0) or 0)
        dy_spread_sig = float(bd.get("dy_spread_sig", 0.0))  # z-score from model
        vix_v    = bd.get("vix")
        vix_sig  = 0 if (vix_v is None or vix_v <= 20) else -1
        pe_pct_v = float(bd.get("pe_percentile", 50))
        pe_sig   = 1 if pe_pct_v < 40 else (-1 if pe_pct_v > 60 else 0)

        records.append({
            "date":           date,
            # raw indicators
            "erp_raw":        erp_raw,
            "mom_raw":        mom_raw,
            "dy_spread_raw":  dy_spread_raw,
            "vix_raw":        vix_raw,
            "pe_pct_raw":     pe_pct_raw,
            "dy_pct_raw":     dy_pct_val,
            # binary signals
            "erp_sig":        erp_sig,
            "mom_sig":        mom_sig,
            "dy_spread_sig":  dy_spread_sig,
            "vix_sig":        vix_sig,
            "pe_sig":         pe_sig,
            "dy_pct_sig":     dy_pct_sig,
            # weights and returns
            "equity_w":       result.equity,
            "debt_w":         result.debt,
            "gold_w":         result.gold,
            "macro_regime":   result.macro_regime,
            "nsei_ret":       float(row["nsei_ret"]),
            "mom_ret":        float(row.get("mom_ret", row["nsei_ret"])),
            "gold_ret":       float(row["gold_ret"]),
        })

    df = pd.DataFrame(records).set_index("date")

    # Forward Nifty returns: 1m, 2m, 3m ahead (compound)
    nsei = df["nsei_ret"]
    df["fwd_1m"]  = nsei.shift(-1)
    df["fwd_2m"]  = ((1 + nsei.shift(-1)) * (1 + nsei.shift(-2)) - 1)
    df["fwd_3m"]  = ((1 + nsei.shift(-1)) * (1 + nsei.shift(-2)) * (1 + nsei.shift(-3)) - 1)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# DEBUG 1 — SIGNAL FIRING AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def debug1_signal_audit(panel: pd.DataFrame) -> pd.DataFrame:
    print(f"\n{SEP}")
    print("  DEBUG 1 — SIGNAL FIRING AUDIT")
    print(SEP)

    SIGNALS = {
        "ERP":         "erp_sig",
        "Momentum":    "mom_sig",
        "DY_Spread":   "dy_spread_sig",
        "VIX":         "vix_sig",
        "PE_pct":      "pe_sig",
        "DY_Pct(info)":"dy_pct_sig",
    }

    rows = []
    for label, col in SIGNALS.items():
        s        = panel[col].dropna()
        n        = len(s)
        bull_pct = (s ==  1).sum() / n * 100
        bear_pct = (s == -1).sum() / n * 100
        neut_pct = (s ==  0).sum() / n * 100

        # Avg equity_w when this signal is bullish vs bearish
        eq = panel["equity_w"]
        eq_bull = eq[panel[col] ==  1].mean()
        eq_bear = eq[panel[col] == -1].mean()
        eq_neut = eq[panel[col] ==  0].mean()

        flag = "⚠ STRUCTURAL BIAS — recalibrate threshold" if bear_pct > BIAS_THR * 100 else ""

        rows.append({
            "Signal":         label,
            "Bullish %":      round(bull_pct, 1),
            "Neutral %":      round(neut_pct, 1),
            "Bearish %":      round(bear_pct, 1),
            "Eq% (bull)":     round(eq_bull * 100, 1) if not np.isnan(eq_bull) else "—",
            "Eq% (neut)":     round(eq_neut * 100, 1) if not np.isnan(eq_neut) else "—",
            "Eq% (bear)":     round(eq_bear * 100, 1) if not np.isnan(eq_bear) else "—",
            "Flag":           flag,
        })

    result = pd.DataFrame(rows).set_index("Signal")

    print(f"\n  {'Signal':<14}  {'Bull%':>6}  {'Neut%':>6}  {'Bear%':>6}  "
          f"{'Eq%(bull)':>9}  {'Eq%(neut)':>9}  {'Eq%(bear)':>9}  Note")
    print(sep)
    for sig, row in result.iterrows():
        flag_s = row["Flag"][:32] if row["Flag"] else ""
        print(
            f"  {sig:<14}  {row['Bullish %']:>6.1f}  {row['Neutral %']:>6.1f}  "
            f"{row['Bearish %']:>6.1f}  {str(row['Eq% (bull)']):>9}  "
            f"{str(row['Eq% (neut)']):>9}  {str(row['Eq% (bear)']):>9}  {flag_s}"
        )

    # Summary: months model was overall bearish vs overall bullish
    composite = (
        0.45 * panel["mom_sig"]
        + 0.35 * panel["erp_sig"]
        + 0.15 * panel["dy_spread_sig"]
        + 0.10 * panel["vix_sig"]
        + 0.05 * panel["pe_sig"]
    )
    bull_months = (composite > 0).sum()
    bear_months = (composite < 0).sum()
    neut_months = (composite == 0).sum()
    n_total     = len(composite.dropna())
    print(f"\n  Composite signal (weighted): "
          f"Bullish {bull_months}/{n_total} ({bull_months/n_total*100:.1f}%)  "
          f"Bearish {bear_months}/{n_total} ({bear_months/n_total*100:.1f}%)  "
          f"Neutral {neut_months}/{n_total} ({neut_months/n_total*100:.1f}%)")

    print(f"\n  Average equity allocation by composite direction:")
    panel_c = panel.copy()
    panel_c["composite"] = composite
    for label, mask in [
        ("Composite Bullish (>0)", panel_c["composite"] > 0),
        ("Composite Neutral (=0)", panel_c["composite"] == 0),
        ("Composite Bearish (<0)", panel_c["composite"] < 0),
    ]:
        eq = panel_c.loc[mask, "equity_w"].mean()
        nsei_avg = panel_c.loc[mask, "nsei_ret"].mean() * 12 * 100
        print(f"    {label:<28}  avg eq={eq*100:.1f}%  avg Nifty ann={nsei_avg:.1f}%")

    return result


# ══════════════════════════════════════════════════════════════════════════════
# DEBUG 2 — CORRELATION VS THRESHOLD MISMATCH
# ══════════════════════════════════════════════════════════════════════════════

def debug2_correlation_mismatch(panel: pd.DataFrame) -> pd.DataFrame:
    print(f"\n{SEP}")
    print("  DEBUG 2 — CORRELATION VS THRESHOLD MISMATCH")
    print(SEP)
    print("  Pearson r: raw continuous indicator vs forward Nifty return")
    print("             binary signal (−1/0/+1) vs forward Nifty return")
    print("  'Loss' = raw_r − binary_r  (how much binarisation costs)")
    print("  ⚠  flagged if Loss > 0.10\n")

    PAIRS = {
        "ERP":        ("erp_raw",       "erp_sig"),
        "Momentum":   ("mom_raw",        "mom_sig"),
        "DY_Spread":  ("dy_spread_raw",  "dy_spread_sig"),
        "VIX":        ("vix_raw",        "vix_sig"),
        "PE_pct":     ("pe_pct_raw",     "pe_sig"),
        "DY_Pct":     ("dy_pct_raw",     "dy_pct_sig"),
    }

    print(f"  {'Signal':<12}  {'Horizon':>7}  {'Raw r':>7}  {'Binary r':>8}  "
          f"{'Loss':>6}  Note")
    print(sep)

    rows = []
    for label, (raw_col, bin_col) in PAIRS.items():
        for hz_label, fwd_col in [("1m fwd", "fwd_1m"), ("3m fwd", "fwd_3m")]:
            sub = panel[[raw_col, bin_col, fwd_col]].dropna()
            if len(sub) < 12:
                continue

            # Note: for VIX, higher VIX is bearish, so we invert raw to align direction
            raw_vals = sub[raw_col]
            if label == "VIX":
                raw_vals = -raw_vals   # invert: higher VIX = more bearish

            raw_r = float(raw_vals.corr(sub[fwd_col]))
            bin_r = float(sub[bin_col].corr(sub[fwd_col]))
            loss  = raw_r - bin_r
            flag  = "⚠ threshold destroys signal" if abs(loss) > 0.10 else ""

            print(
                f"  {label:<12}  {hz_label:>7}  {raw_r:>+7.3f}  {bin_r:>+8.3f}  "
                f"{loss:>+6.3f}  {flag}"
            )
            rows.append({
                "Signal": label, "Horizon": hz_label,
                "Raw_r": round(raw_r, 3), "Binary_r": round(bin_r, 3),
                "Loss": round(loss, 3), "Flag": flag,
            })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# DEBUG 3 — EQUITY RETURN ATTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════

def debug3_equity_attribution(panel: pd.DataFrame) -> pd.DataFrame:
    print(f"\n{SEP}")
    print("  DEBUG 3 — EQUITY RETURN ATTRIBUTION")
    print(SEP)
    print("  When equity_w > 40%: model equity proxy vs pure Nifty")
    print("  Model equity = 50% MOM100.NS + 50% ^NSEI")
    print("  Tracking diff = model_equity_ret − nsei_ret\n")

    high_eq = panel[panel["equity_w"] > 0.40].copy()

    # Compute blended equity return (50/50 Nifty + MOM100)
    high_eq["model_eq_ret"] = (
        0.5 * high_eq["nsei_ret"] + 0.5 * high_eq["mom_ret"]
    )
    high_eq["tracking_diff"] = high_eq["model_eq_ret"] - high_eq["nsei_ret"]

    # Annual breakdown
    rows = []
    for year, grp in high_eq.groupby(high_eq.index.year):
        n          = len(grp)
        avg_eq_w   = grp["equity_w"].mean()
        nsei_ann   = float((1 + grp["nsei_ret"]).prod() ** (12 / max(n, 1)) - 1) * 100
        model_ann  = float((1 + grp["model_eq_ret"]).prod() ** (12 / max(n, 1)) - 1) * 100
        track_avg  = grp["tracking_diff"].mean() * 100
        track_ann  = grp["tracking_diff"].mean() * 12 * 100

        flag = ""
        if track_avg < -0.3:
            flag = "⚠ MOM100 dragging equity returns"
        elif track_avg > 0.3:
            flag = "✓ MOM100 adding value"

        print(
            f"  {year}  ({n:>2} high-eq months, avg eq={avg_eq_w*100:.0f}%)  "
            f"Nifty={nsei_ann:>+6.1f}%  ModelEq={model_ann:>+6.1f}%  "
            f"TrackDiff={track_avg:>+5.2f}%/mo ({track_ann:>+5.1f}%/yr)  {flag}"
        )
        rows.append({
            "Year": year, "High_Eq_Months": n,
            "Avg_Eq_W": round(avg_eq_w, 3),
            "Nifty_Ann_%": round(nsei_ann, 2),
            "ModelEq_Ann_%": round(model_ann, 2),
            "Track_Diff_Monthly_%": round(track_avg, 3),
            "Track_Diff_Annual_%": round(track_ann, 2),
        })

    df = pd.DataFrame(rows)
    total_months   = len(high_eq)
    overall_track  = high_eq["tracking_diff"].mean() * 100
    pct_pos_track  = (high_eq["tracking_diff"] > 0).mean() * 100
    print(f"\n  Overall ({total_months} high-equity months):")
    print(f"    Avg monthly tracking diff : {overall_track:>+.3f}%/month  "
          f"({overall_track * 12:>+.2f}%/year)")
    print(f"    Months MOM100 beats Nifty : {pct_pos_track:.1f}%")

    conclusion = (
        "  Conclusion: MOM100 adds value overall — keep 50/50 blend."
        if overall_track > 0 else
        "  Conclusion: MOM100 is a drag — consider reducing to 30% or removing."
    )
    print(conclusion)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# DEBUG 4 — MOMENTUM WITHIN EQUITY (conditional instrument switching)
# ══════════════════════════════════════════════════════════════════════════════

def _load_monthly_returns(ticker: str) -> pd.Series | None:
    """Load from cache or download from yfinance, return monthly % returns."""
    safe  = ticker.replace("^", "").replace(".", "_")
    cache = _CACHE_DIR / f"{safe}_daily.parquet"
    if cache.exists():
        try:
            df    = pd.read_parquet(cache)
            daily = df.iloc[:, 0].dropna()
            ret   = daily.resample("ME").last().pct_change().dropna()
            ret.name = ticker
            return ret
        except Exception:
            pass
    try:
        df    = yf.download(ticker, start="2013-01-01", end="2026-04-01",
                            auto_adjust=True, progress=False)
        if df.empty:
            return None
        daily = df["Close"].squeeze().dropna()
        ret   = daily.resample("ME").last().pct_change().dropna()
        ret.name = ticker
        return ret
    except Exception:
        return None


def debug4_momentum_equity_switch(panel: pd.DataFrame) -> dict:
    print(f"\n{SEP}")
    print("  DEBUG 4 — MOMENTUM WITHIN EQUITY (conditional instrument switching)")
    print(SEP)
    print("  Bullish momentum  (mom_sig=+1) → MOM100.NS  (momentum factor)")
    print("  Neutral momentum  (mom_sig= 0) → ^NSEI       (large-cap)")
    print("  Bearish momentum  (mom_sig=−1) → JUNIORBEES.NS (Nifty Next-50)")
    print("  Compare CAGR / Sharpe vs baseline (50% MOM100 + 50% Nifty always)\n")

    # Load all three equity instruments
    mom100_ret   = _load_monthly_returns("MOM100.NS")
    nsei_ret_s   = _load_monthly_returns("^NSEI")
    junior_ret   = _load_monthly_returns("JUNIORBEES.NS")

    for name, s in [("MOM100.NS", mom100_ret), ("^NSEI", nsei_ret_s), ("JUNIORBEES.NS", junior_ret)]:
        status = f"{len(s)} months" if s is not None else "UNAVAILABLE"
        print(f"  {name:<18}: {status}")

    if mom100_ret is None or nsei_ret_s is None:
        print("\n  Cannot run DEBUG 4 — required price data missing.")
        return {}

    # Align all series to panel index
    idx = panel.index
    nsei_a   = nsei_ret_s.reindex(idx)
    mom100_a = mom100_ret.reindex(idx)
    junior_a = junior_ret.reindex(idx) if junior_ret is not None else pd.Series(np.nan, index=idx)
    # Fallback: if JUNIORBEES missing for a month, use NSEI
    junior_a = junior_a.combine_first(nsei_a)

    mom_sig = panel["mom_sig"]
    eq_w    = panel["equity_w"]
    debt_w  = panel["debt_w"]
    gold_w  = panel["gold_w"]
    gold_r  = panel["gold_ret"]

    # ── Baseline: 50% MOM100 + 50% NSEI always ────────────────────────────
    eq_baseline  = 0.5 * nsei_a + 0.5 * mom100_a
    port_baseline = eq_w * eq_baseline + debt_w * LIQUID_RET + gold_w * gold_r

    # ── Switched: conditional by momentum signal ───────────────────────────
    eq_switched = pd.Series(np.nan, index=idx)
    eq_switched[mom_sig ==  1] = mom100_a[mom_sig ==  1]
    eq_switched[mom_sig ==  0] = nsei_a[mom_sig ==  0]
    eq_switched[mom_sig == -1] = junior_a[mom_sig == -1]
    eq_switched = eq_switched.combine_first(nsei_a)   # fill any gaps

    port_switched = eq_w * eq_switched + debt_w * LIQUID_RET + gold_w * gold_r

    # ── Pure Nifty only (single instrument baseline) ───────────────────────
    port_nsei_only = eq_w * nsei_a + debt_w * LIQUID_RET + gold_w * gold_r

    # Drop NaNs — align on common valid months
    common = port_baseline.dropna().index.intersection(
        port_switched.dropna().index
    ).intersection(port_nsei_only.dropna().index)

    pb  = port_baseline.loc[common]
    ps  = port_switched.loc[common]
    pn  = port_nsei_only.loc[common]
    msig = mom_sig.loc[common]

    cagr_b  = _cagr(pb)  * 100
    cagr_s  = _cagr(ps)  * 100
    cagr_n  = _cagr(pn)  * 100
    shr_b   = _sharpe(pb)
    shr_s   = _sharpe(ps)
    shr_n   = _sharpe(pn)
    mdd_b   = _max_drawdown(pb) * 100
    mdd_s   = _max_drawdown(ps) * 100

    print(f"\n  {'Strategy':<36}  {'CAGR':>7}  {'Sharpe':>7}  {'MaxDD':>7}")
    print(sep)
    print(f"  {'Nifty-only equity proxy':<36}  {cagr_n:>7.2f}%  {shr_n:>7.3f}  —")
    print(f"  {'Baseline (50% MOM100 + 50% Nifty)':<36}  {cagr_b:>7.2f}%  {shr_b:>7.3f}  {mdd_b:>6.2f}%")
    print(f"  {'Switched (momentum-conditional)':<36}  {cagr_s:>7.2f}%  {shr_s:>7.3f}  {mdd_s:>6.2f}%")
    print(f"\n  CAGR improvement vs baseline : {cagr_s - cagr_b:>+.2f}pp")
    print(f"  CAGR improvement vs Nifty-only: {cagr_s - cagr_n:>+.2f}pp")

    # Month-by-month instrument usage
    bull_m = (msig == 1).sum()
    neut_m = (msig == 0).sum()
    bear_m = (msig == -1).sum()
    n_tot  = len(msig)
    print(f"\n  Instrument usage ({n_tot} months):")
    print(f"    MOM100    (bullish months): {bull_m:>3}  ({bull_m/n_tot*100:.1f}%)")
    print(f"    NSEI      (neutral months): {neut_m:>3}  ({neut_m/n_tot*100:.1f}%)")
    print(f"    JUNIORBEES (bearish months): {bear_m:>3}  ({bear_m/n_tot*100:.1f}%)")

    # Year-by-year delta
    print(f"\n  Year-by-year CAGR improvement (switched − baseline):")
    print(f"  {'Year':<6}  {'Baseline%':>10}  {'Switched%':>10}  {'Delta':>7}  MomSig")
    delta_rows = []
    for yr, grp_b in pb.groupby(pb.index.year):
        grp_s   = ps.loc[grp_b.index]
        grp_sig = msig.loc[grp_b.index]
        n       = len(grp_b)
        c_b     = float((1 + grp_b).prod() ** (12 / max(n, 1)) - 1) * 100
        c_s     = float((1 + grp_s).prod() ** (12 / max(n, 1)) - 1) * 100
        delta   = c_s - c_b
        sig_summary = (
            f"bull={( grp_sig==1).sum()}/neut={(grp_sig==0).sum()}/bear={(grp_sig==-1).sum()}"
        )
        flag = " ✓" if delta > 0.5 else (" ✗" if delta < -0.5 else "  ~")
        print(f"  {yr:<6}  {c_b:>10.2f}%  {c_s:>10.2f}%  {delta:>+7.2f}pp  {sig_summary}{flag}")
        delta_rows.append({
            "Year": yr, "Baseline_CAGR_%": round(c_b, 2),
            "Switched_CAGR_%": round(c_s, 2), "Delta_pp": round(delta, 2),
            "Bullish_months": int((grp_sig == 1).sum()),
            "Neutral_months": int((grp_sig == 0).sum()),
            "Bearish_months": int((grp_sig == -1).sum()),
        })

    conclusion = (
        "  Conclusion: Switching instruments HELPS — recommend conditional equity proxy."
        if cagr_s > cagr_b else
        "  Conclusion: Switching instruments HURTS — keep 50/50 blend."
    )
    print(f"\n{conclusion}")

    return {
        "cagr_baseline":  cagr_b,
        "cagr_switched":  cagr_s,
        "cagr_nsei_only": cagr_n,
        "sharpe_baseline": shr_b,
        "sharpe_switched": shr_s,
        "delta_pp":        cagr_s - cagr_b,
        "delta_rows":      pd.DataFrame(delta_rows),
    }


# ══════════════════════════════════════════════════════════════════════════════
# DEBUG 5 — GOLDILOCKS GOLD SENSITIVITY TEST
# ══════════════════════════════════════════════════════════════════════════════

def debug5_goldilocks_gold_sensitivity(panel: pd.DataFrame, data: dict) -> dict:
    """Stress-test: how dependent is the 22.45% CAGR on gold in GOLDILOCKS months?

    Runs the full upgraded backtest three times with gold_ret in GOLDILOCKS
    months modified per scenario.  Everything else — signals, weights, regime
    detection, equity blending — is identical across all three runs.

    Scenarios
    ---------
    A  Historical gold returns (as-is, etf study showed ~+40.1% ann in GK)
    B  Gold returns halved     (~+20% ann in GOLDILOCKS months)
    C  Gold returns at Nifty   (~+10% ann — gold earns what Nifty earns that month)
    """
    print(f"\n{SEP}")
    print("  DEBUG 5 — GOLDILOCKS GOLD SENSITIVITY TEST")
    print(SEP)
    print("  Question: how much of the 22.45% CAGR depends on gold performing")
    print("  +40% ann in GOLDILOCKS months?  Three gold-return scenarios tested.")
    print("  Signals, weights, equity blending unchanged across all scenarios.\n")

    monthly = data["monthly"]

    # ── 1. Identify GOLDILOCKS months from pre-built panel ─────────────────
    gk_mask   = panel["macro_regime"] == "GOLDILOCKS"
    gk_months = panel.index[gk_mask]
    gk_idx    = monthly.index.intersection(gk_months)   # aligned to monthly index
    n_gk      = len(gk_idx)
    n_total   = len(monthly)

    if n_gk == 0:
        print("  ⚠ No GOLDILOCKS months found in panel — cannot run sensitivity test.")
        return {}

    # ── 2. Characterise actual gold returns in GOLDILOCKS ──────────────────
    gk_gold_actual  = monthly.loc[gk_idx, "gold_ret"].dropna()
    gk_gold_ann     = float(
        (1 + gk_gold_actual).prod() ** (12 / max(len(gk_gold_actual), 1)) - 1
    )
    gk_gold_avg_m   = float(gk_gold_actual.mean())
    gk_nsei_avg_ann = float(
        (1 + monthly.loc[gk_idx, "nsei_ret"].dropna()).prod()
        ** (12 / max(n_gk, 1)) - 1
    )

    non_gk_idx      = monthly.index.difference(gk_idx)
    non_gk_gold     = monthly.loc[non_gk_idx, "gold_ret"].dropna()
    non_gk_gold_ann = float(
        (1 + non_gk_gold).prod() ** (12 / max(len(non_gk_gold), 1)) - 1
    ) if len(non_gk_gold) > 0 else 0.0

    print(f"  GOLDILOCKS months   : {n_gk} / {n_total}  ({n_gk / n_total * 100:.1f}% of backtest)")
    print(f"  Gold in GOLDILOCKS  : {gk_gold_ann * 100:>+.1f}% ann  "
          f"(avg {gk_gold_avg_m * 100:>+.2f}%/month over {len(gk_gold_actual)} months)")
    print(f"  Nifty in GOLDILOCKS : {gk_nsei_avg_ann * 100:>+.1f}% ann  "
          f"(gold/equity spread = {(gk_gold_ann - gk_nsei_avg_ann) * 100:>+.1f}pp)")
    print(f"  Gold outside GK     : {non_gk_gold_ann * 100:>+.1f}% ann  "
          f"(unchanged across all scenarios)")

    # ── 3. Build scenario monthly DataFrames ──────────────────────────────
    def _make_scenario_monthly(scenario: str) -> pd.DataFrame:
        df = monthly.copy()
        if scenario == "A":
            pass  # historical as-is
        elif scenario == "B":
            # Scale each GOLDILOCKS month's gold_ret by 0.5
            # Roughly halves the compound return in GK months (40% ann → ~20% ann)
            df.loc[gk_idx, "gold_ret"] = df.loc[gk_idx, "gold_ret"] * 0.5
        elif scenario == "C":
            # Replace GOLDILOCKS gold_ret with Nifty return for that month
            # Gold earns what Nifty earns — ~10% ann level
            df.loc[gk_idx, "gold_ret"] = df.loc[gk_idx, "nsei_ret"]
        return df

    # ── 4. Run backtest for each scenario ─────────────────────────────────
    SCENARIOS = {
        "A": "Historical gold     (~+40% ann in GOLDILOCKS)",
        "B": "Gold returns halved (~+20% ann in GOLDILOCKS)",
        "C": "Gold = Nifty return (~+10% ann in GOLDILOCKS)",
    }

    print(f"\n  Running 3 backtests (upgraded model, monthly rebalancing) …")

    results: dict[str, dict] = {}
    for sc_key, sc_label in SCENARIOS.items():
        sc_monthly = _make_scenario_monthly(sc_key)

        # Measure actual GK gold ann in this scenario
        sc_gk_g = sc_monthly.loc[gk_idx, "gold_ret"].dropna()
        sc_gk_ann = float(
            (1 + sc_gk_g).prod() ** (12 / max(len(sc_gk_g), 1)) - 1
        ) if len(sc_gk_g) > 0 else 0.0

        # Pass modified monthly to run_backtest via a shallow data copy
        sc_data    = {**data, "monthly": sc_monthly}
        sc_df      = run_backtest("upgraded", sc_data, frequency="monthly")

        rets   = sc_df["ret"]
        cagr   = _cagr(rets)   * 100
        sharpe = _sharpe(rets)
        mdd    = _max_drawdown(rets) * 100

        # Year-by-year returns for this scenario (used in detail table)
        yoy = {}
        for yr, grp in sc_df["ret"].groupby(sc_df.index.year):
            n = len(grp)
            yoy[yr] = float((1 + grp).prod() ** (12 / max(n, 1)) - 1) * 100

        results[sc_key] = {
            "label":      sc_label,
            "gk_gold_ann": sc_gk_ann * 100,
            "cagr":       cagr,
            "sharpe":     sharpe,
            "mdd":        mdd,
            "yoy":        yoy,
        }

    # ── 5. Print summary table ─────────────────────────────────────────────
    sep72 = "─" * 72
    print(f"\n  {sep72}")
    print(f"  GOLDILOCKS GOLD SENSITIVITY — SUMMARY TABLE")
    print(f"  {sep72}")
    print(f"  {'Scen':<4}  {'Description':<38}  {'GK Gold':>8}  "
          f"{'CAGR':>7}  {'Sharpe':>7}  {'MaxDD':>7}  {'CAGR Δ':>8}")
    print(f"  {sep72}")

    cagr_a = results["A"]["cagr"]
    for sc_key in ["A", "B", "C"]:
        r    = results[sc_key]
        drop = r["cagr"] - cagr_a
        drop_s = f"  base" if sc_key == "A" else f"{drop:>+.2f}pp"
        print(
            f"  {sc_key:<4}  {r['label']:<38}  {r['gk_gold_ann']:>+7.1f}%  "
            f"{r['cagr']:>6.2f}%  {r['sharpe']:>7.3f}  {r['mdd']:>6.2f}%  {drop_s}"
        )

    # ── 6. Year-by-year delta table (A vs C, worst case) ──────────────────
    print(f"\n  Year-by-year CAGR  (Scenario A vs C — worst-case gold haircut):")
    print(f"  {'Year':<6}  {'Scen A (%)':>10}  {'Scen C (%)':>10}  {'Delta':>8}  GK months")
    print(f"  {'─'*52}")
    yoy_a = results["A"]["yoy"]
    yoy_c = results["C"]["yoy"]
    for yr in sorted(yoy_a):
        ca  = yoy_a.get(yr, float("nan"))
        cc  = yoy_c.get(yr, float("nan"))
        d   = cc - ca if not (np.isnan(ca) or np.isnan(cc)) else float("nan")
        # Count GOLDILOCKS months in this year
        gk_yr = gk_idx[gk_idx.year == yr]
        flag  = f"  ⚠" if (not np.isnan(d) and d < -3.0) else ""
        print(
            f"  {yr:<6}  {ca:>10.2f}%  {cc:>10.2f}%  {d:>+8.2f}pp  "
            f"{len(gk_yr):>2} months{flag}"
        )

    # ── 7. Verdict ────────────────────────────────────────────────────────
    drop_b = results["B"]["cagr"] - cagr_a
    drop_c = results["C"]["cagr"] - cagr_a

    print(f"\n  {sep72}")
    print(f"  VERDICT — Gold dependency in GOLDILOCKS regime:")
    print(f"    Scenario B (gold halved, ~20% ann) : CAGR drop = {drop_b:>+.2f}pp")
    print(f"    Scenario C (gold = Nifty, ~10% ann): CAGR drop = {drop_c:>+.2f}pp")
    print()

    if abs(drop_c) < 1.0:
        print(f"  ✓ ROBUST — Even replacing GOLDILOCKS gold with Nifty returns costs only")
        print(f"    {drop_c:+.2f}pp CAGR.  Strategy is not materially dependent on gold alpha.")
    elif abs(drop_c) < 3.0:
        print(f"  ~ MODERATE dependency — A full gold haircut in GOLDILOCKS costs {drop_c:+.2f}pp.")
        print(f"    Strategy viable but gold performance meaningfully boosts results.")
    else:
        print(f"  ⚠ HIGH dependency — Full gold haircut (C) costs {drop_c:+.2f}pp CAGR.")
        print(f"    Half haircut (B) already costs {drop_b:+.2f}pp.  Strategy leans heavily on")
        print(f"    gold outperformance in GOLDILOCKS; consider adding gold momentum filter.")

    print(f"  {sep72}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# REPORT CSV SAVER
# ══════════════════════════════════════════════════════════════════════════════

def save_debug_report(
    panel:      pd.DataFrame,
    d1:         pd.DataFrame,
    d2:         pd.DataFrame,
    d3:         pd.DataFrame,
    d4:         dict,
) -> None:
    """Save a consolidated CSV with per-month signal data and summary sheets."""
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Sheet 1: per-month signal panel
    export_cols = [
        "erp_raw", "mom_raw", "dy_spread_raw", "vix_raw", "pe_pct_raw",
        "erp_sig", "mom_sig", "dy_spread_sig", "vix_sig", "pe_sig",
        "equity_w", "debt_w", "gold_w", "macro_regime",
        "nsei_ret", "fwd_1m", "fwd_3m",
    ]
    panel[export_cols].to_csv(REPORT_CSV, index_label="date")
    print(f"\n  Signal panel saved → {REPORT_CSV}")

    # Sheet 2: debug1 signal audit
    d1_path = REPORT_CSV.parent / "debug1_signal_audit.csv"
    d1.to_csv(d1_path)
    print(f"  Signal audit saved → {d1_path}")

    # Sheet 3: debug2 correlation
    if not d2.empty:
        d2_path = REPORT_CSV.parent / "debug2_correlation.csv"
        d2.to_csv(d2_path, index=False)
        print(f"  Correlation table saved → {d2_path}")

    # Sheet 4: debug3 equity attribution
    if not d3.empty:
        d3_path = REPORT_CSV.parent / "debug3_equity_attribution.csv"
        d3.to_csv(d3_path, index=False)
        print(f"  Equity attribution saved → {d3_path}")

    # Sheet 5: debug4 momentum switch
    if d4 and "delta_rows" in d4:
        d4_path = REPORT_CSV.parent / "debug4_momentum_switch.csv"
        d4["delta_rows"].to_csv(d4_path, index=False)
        print(f"  Momentum switch saved → {d4_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\n{SEP}")
    print("  QUANT-LAB · MODEL DIAGNOSTIC REPORT")
    print(f"  Period : Nov 2015 – Mar 2026")
    print(SEP)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\nLoading dataset (using cached data) …")
    data = build_dataset()

    # ── Build signal panel (re-run model for every month) ─────────────────
    print("\nRe-running model for every month to capture per-signal data …")
    panel = load_or_rebuild_signal_panel(data)
    print(f"  Signal panel: {len(panel)} months  "
          f"({panel.index[0].date()} → {panel.index[-1].date()})")

    # ── Run all five diagnostics ───────────────────────────────────────────
    d1 = debug1_signal_audit(panel)
    d2 = debug2_correlation_mismatch(panel)
    d3 = debug3_equity_attribution(panel)
    d4 = debug4_momentum_equity_switch(panel)
    d5 = debug5_goldilocks_gold_sensitivity(panel, data)

    # ── Final summary ──────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  DIAGNOSTIC SUMMARY")
    print(SEP)

    # D1 structural biases
    biased = [s for s, row in d1.iterrows() if row.get("Flag")]
    if biased:
        print(f"  ⚠ Structural bias detected in: {', '.join(biased)}")
    else:
        print("  ✓ No signal fires bearish > 70% of months — no structural bias")

    # D2 threshold losses
    if not d2.empty:
        bad = d2[abs(d2["Loss"]) > 0.10]
        if not bad.empty:
            for _, r in bad.iterrows():
                print(f"  ⚠ {r['Signal']} {r['Horizon']}: binarisation costs "
                      f"{r['Loss']:+.3f} Pearson r — reconsider threshold")
        else:
            print("  ✓ All binary thresholds preserve signal quality (loss < 0.10)")

    # D3 equity proxy
    if not d3.empty:
        overall = d3["Track_Diff_Annual_%"].mean()
        print(f"  {'✓' if overall > 0 else '⚠'} Equity proxy tracking: "
              f"{overall:+.2f}%/yr vs pure Nifty "
              f"({'MOM100 adds alpha' if overall > 0 else 'MOM100 drags — reduce weight'})")

    # D4 momentum switching
    if d4:
        delta = d4.get("delta_pp", 0)
        print(f"  {'✓' if delta > 0 else '⚠'} Momentum equity switch: "
              f"{delta:+.2f}pp CAGR vs fixed blend "
              f"({'adopt conditional proxy' if delta > 0 else 'keep current proxy'})")

    # D5 gold sensitivity
    if d5:
        drop_c = d5.get("C", {}).get("cagr", 0) - d5.get("A", {}).get("cagr", 0)
        cagr_a = d5.get("A", {}).get("cagr", 0)
        verdict = (
            "ROBUST — gold alpha in GOLDILOCKS is bonus, not load-bearing"
            if abs(drop_c) < 1.0 else
            "MODERATE dependency — gold alpha meaningfully lifts CAGR"
            if abs(drop_c) < 3.0 else
            "HIGH dependency — add gold momentum filter to hedge GK gold risk"
        )
        print(f"  {'✓' if abs(drop_c) < 3.0 else '⚠'} Gold sensitivity (GK): "
              f"base={cagr_a:.2f}%  worst-case drop={drop_c:+.2f}pp  → {verdict}")

    # ── Save CSV ────────────────────────────────────────────────────────────
    save_debug_report(panel, d1, d2, d3, d4)
    print(f"\n{SEP}")
    print("  Diagnostic complete.")
    print(SEP)
