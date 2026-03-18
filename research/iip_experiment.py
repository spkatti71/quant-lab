"""
research/iip_experiment.py
==========================
Spec 04: Side-by-side regime comparison — GDP vs IIP earnings proxy.

Model A: current model, annual GDP YoY drives regime earnings signal.
Model B: identical model, 3m-smoothed IIP YoY replaces GDP.

Isolated experiment — tactical_model.py is NOT modified.

Run:  python research/iip_experiment.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from allocation.full_backtest_comparison import (
    LIQUID_RET, RF_MONTHLY, CAPITAL, BROKERAGE, DRIFT_BREACH_THRESHOLD,
    build_dataset, _build_upgraded_signals, _drift_weights, _port_return,
    _cagr, _sharpe, _max_drawdown,
)
from allocation.tactical_model import (
    TacticalModel, TacticalSignals, AllocationResult,
    REGIME_BASES, REGIME_DESCRIPTIONS, REGIME_DEBT_SPLIT,
    detect_regime, _compute_regime_inputs,
)
import data.loaders as loaders

OUT_DIR  = BASE_DIR / "reports" / "csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "iip_experiment_results.json"


# ══════════════════════════════════════════════════════════════════════════════
# IIP REGIME CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

def _iip_earnings_trend(iip_history: pd.Series | None) -> float:
    """Derive earnings-growth-trend scalar from IIP monthly series.

    IIP signal:
      3-month smoothed YoY > 0  → industrial output improving → trend > 0
      3-month smoothed YoY ≤ 0  → industrial output declining → trend ≤ 0

    We return the smoothed YoY value directly so detect_regime() can threshold
    it as trend > 0 / ≤ 0, identical to how it handles the GDP signal.

    Returns 0.0 if history is insufficient (< 15 months needed for YoY + 3m smooth).
    """
    if iip_history is None:
        return 0.0
    s = iip_history.dropna()
    if len(s) < 15:
        return 0.0

    # YoY % change (12m ago)
    yoy = s.pct_change(12).dropna()
    if len(yoy) < 3:
        return 0.0

    # 3-month rolling mean to smooth noise
    smoothed = yoy.rolling(3).mean().dropna()
    if len(smoothed) == 0:
        return 0.0

    return float(smoothed.iloc[-1])


def _compute_regime_inputs_iip(
    pe_history:   pd.Series | None,
    cpi_history:  pd.Series | None,
    iip_history:  pd.Series | None,
    nifty_series: pd.Series | None = None,
) -> tuple[float, float]:
    """IIP variant of _compute_regime_inputs().

    Earnings trend comes from IIP (primary) → Nifty 12m return (fallback).
    CPI trend is unchanged.
    """
    earnings_trend = _iip_earnings_trend(iip_history)

    # Fallback to Nifty 12m return if IIP unavailable
    if earnings_trend == 0.0 and iip_history is None and nifty_series is not None:
        ns = nifty_series.dropna()
        if len(ns) >= 252:
            earnings_trend = float(ns.iloc[-1] / ns.iloc[-252] - 1) * 100.0

    cpi_trend = 0.0
    if cpi_history is not None:
        cpi_clean = cpi_history.dropna()
        if len(cpi_clean) >= 4:
            cpi_trend = float(cpi_clean.iloc[-1] - cpi_clean.iloc[-4])

    return cpi_trend, earnings_trend


# ══════════════════════════════════════════════════════════════════════════════
# SIGNAL BUILDER — IIP variant (mirrors _build_upgraded_signals but overrides
#                  gdp_history with None and passes iip_history)
# ══════════════════════════════════════════════════════════════════════════════

def _build_iip_signals(
    row:         pd.Series,
    date:        pd.Timestamp,
    pe_hist:     pd.Series,
    dy_series:   pd.Series,
    cpi_series:  pd.Series | None,
    gsec_series: pd.Series,
    iip_series:  pd.Series,
    vix_monthly: pd.Series | None = None,
    repo_series: pd.Series | None = None,
    dxy_monthly: pd.Series | None = None,
    brent_daily: pd.Series | None = None,
) -> TacticalSignals:
    """TacticalSignals with gdp_history=None so the model falls through to the
    Nifty momentum fallback — then we override macro_regime externally."""
    vix_val  = float(row["vix_close"]) if pd.notna(row.get("vix_close")) else None
    prev_me  = (date - pd.offsets.MonthEnd(1))
    dy_hist  = dy_series.loc[:prev_me] if len(dy_series.loc[:prev_me]) > 0 else None
    dy_now   = float(dy_series.loc[:prev_me].iloc[-1]) if dy_hist is not None and len(dy_hist) > 0 else None
    cpi_hist  = cpi_series.loc[:date] if cpi_series is not None else None
    gsec_hist = gsec_series.loc[:date]
    vix_hist  = vix_monthly.loc[:date] if vix_monthly is not None else None
    repo_now  = float(row["RBI_Repo"]) if pd.notna(row.get("RBI_Repo")) else None
    dxy_hist  = dxy_monthly.loc[:date] if dxy_monthly is not None else None
    brent_hist = brent_daily.loc[:date] if brent_daily is not None else None

    return TacticalSignals(
        nifty_pe          = float(row["Nifty_PE"]),
        gsec_yield_pct    = float(row["GSec_Yield"]),
        nifty_series      = row["nsei_daily"],
        gold_series       = row["gold_daily"],
        pe_history        = pe_hist,
        vix_value         = vix_val,
        div_yield_pct     = dy_now,
        div_yield_history = dy_hist.to_frame().iloc[:, 0] if dy_hist is not None else None,
        cpi_history       = cpi_hist,
        gsec_history      = gsec_hist,
        gdp_history       = None,          # suppress GDP — IIP overrides externally
        vix_history       = vix_hist,
        rbi_repo_pct      = repo_now,
        dxy_monthly       = dxy_hist,
        brent_daily       = brent_hist,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PATCHED MODEL — subclass that swaps in IIP regime detection
# ══════════════════════════════════════════════════════════════════════════════

class TacticalModelIIP(TacticalModel):
    """Subclass of TacticalModel that replaces GDP regime detection with IIP.

    Only _allocate_institutional() is overridden — specifically the regime
    detection step (step 0).  Everything else (signals, weights, RP tilt,
    overlays) is identical to the parent.
    """

    def __init__(self, iip_series: pd.Series, **kwargs):
        super().__init__(**kwargs)
        self._iip_full = iip_series   # full IIP history; sliced per date in allocate()

    def _allocate_institutional(self, signals: TacticalSignals) -> AllocationResult:
        """Override step 0 only: compute regime from IIP instead of GDP."""
        # ── 0. IIP regime detection ───────────────────────────────────────────
        # Determine the current date from the nifty_series endpoint
        if signals.nifty_series is not None and len(signals.nifty_series) > 0:
            current_date = signals.nifty_series.index[-1]
        else:
            current_date = pd.Timestamp.today()

        iip_hist = self._iip_full.loc[:current_date] if self._iip_full is not None else None

        cpi_trend, earnings_trend = _compute_regime_inputs_iip(
            signals.pe_history,
            signals.cpi_history,
            iip_hist,
            nifty_series=signals.nifty_series,
        )

        has_cpi = signals.cpi_history is not None
        has_iip = iip_hist is not None and len(iip_hist.dropna()) >= 15

        if has_cpi and has_iip:
            macro_regime, _ = detect_regime(cpi_trend, earnings_trend)
        else:
            macro_regime = "UNKNOWN"

        # Inject the IIP-derived regime by overriding signals.gdp_history
        # with a dummy non-None value so the parent's regime block fires,
        # then immediately override macro_regime via gdp_history trick.
        # Cleanest approach: just re-use the parent's full allocation flow
        # but patch signals so gdp_history drives the correct regime.
        #
        # We do this by temporarily setting a synthetic gdp_history that
        # encodes the IIP earnings trend as a single-element Series,
        # which the parent's GDP branch will pick up as the earnings signal.
        synthetic_gdp = pd.Series([earnings_trend], index=[current_date], name="iip_proxy")
        signals_patched           = signals
        signals_patched.gdp_history = synthetic_gdp

        return super()._allocate_institutional(signals_patched)


# ══════════════════════════════════════════════════════════════════════════════
# BACKTEST RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def _run_experiment_backtest(
    label:       str,
    data:        dict,
    iip_series:  pd.Series | None = None,   # None → GDP model (A)
) -> pd.DataFrame:
    """Run one backtest leg.  iip_series=None → Model A (GDP); provided → Model B (IIP)."""
    monthly     = data["monthly"]
    pe_full     = data["pe_series"]
    dy_series   = data["dy_series"]
    cpi_series  = data["cpi_series"]
    gsec_full   = data["gsec_series"]
    gdp_series  = data["gdp_series"]
    vix_monthly = data.get("vix_monthly")
    repo_series = data.get("repo_series")
    dxy_monthly = data.get("dxy_monthly")
    brent_daily = data.get("brent_daily")

    use_iip = iip_series is not None

    if use_iip:
        model = TacticalModelIIP(
            iip_series          = iip_series,
            institutional_grade = True,
            rebalance_frequency = "quarterly",
        )
    else:
        model = TacticalModel(
            institutional_grade = True,
            rebalance_frequency = "quarterly",
        )

    first_row  = monthly.iloc[0]
    first_date = monthly.index[0]
    first_pe_h = pe_full.loc[:first_date]

    if use_iip:
        init_sig = _build_iip_signals(
            first_row, first_date, first_pe_h,
            dy_series, cpi_series, gsec_full, iip_series,
            vix_monthly=vix_monthly, repo_series=repo_series,
            dxy_monthly=dxy_monthly, brent_daily=brent_daily,
        )
    else:
        init_sig = _build_upgraded_signals(
            first_row, first_date, first_pe_h,
            dy_series, cpi_series, gsec_full, gdp_series,
            vix_monthly=vix_monthly, repo_series=repo_series,
            dxy_monthly=dxy_monthly, brent_daily=brent_daily,
        )

    init_result = model.allocate(init_sig)
    cur_weights = {
        "equity": init_result.equity,
        "debt":   init_result.debt,
        "gold":   init_result.gold,
    }

    port_value  = float(CAPITAL)
    bm_value    = float(CAPITAL)
    rebal_count = 0
    total_cost  = 0.0
    last_rebal  = None
    prev_gsec: float | None = None
    records: list[dict] = []

    for date, row in monthly.iterrows():
        gsec_now = float(row["GSec_Yield"])
        pe_hist  = pe_full.loc[:date]

        if use_iip:
            sig = _build_iip_signals(
                row, date, pe_hist,
                dy_series, cpi_series, gsec_full, iip_series,
                vix_monthly=vix_monthly, repo_series=repo_series,
                dxy_monthly=dxy_monthly, brent_daily=brent_daily,
            )
        else:
            sig = _build_upgraded_signals(
                row=row, date=date, pe_hist=pe_hist,
                dy_series=dy_series, cpi_series=cpi_series,
                gsec_series=gsec_full, gdp_series=gdp_series,
                vix_monthly=vix_monthly, repo_series=repo_series,
                dxy_monthly=dxy_monthly, brent_daily=brent_daily,
            )

        result = model.allocate(sig)
        target = {"equity": result.equity, "debt": result.debt, "gold": result.gold}

        do_rebal, _ = model.should_rebalance(
            current_date    = date,
            last_rebal_date = last_rebal,
            current_weights = cur_weights,
            target_weights  = target,
            drift_threshold = DRIFT_BREACH_THRESHOLD,
        )

        if do_rebal:
            turnover   = sum(abs(target[k] - cur_weights.get(k, 0)) for k in target)
            trade_cost = BROKERAGE * len(target) * (1 if turnover > 0.001 else 0)
            total_cost    += trade_cost
            cur_weights    = target
            if result.liquid_weight is not None:
                cur_weights["liquid"] = result.liquid_weight
                cur_weights["gilt"]   = result.gilt_weight
            rebal_count   += 1
            last_rebal     = date

        mom_sig_val  = int(result.signal_breakdown.get("dual_momentum", 0))
        macro_regime = result.macro_regime or "UNKNOWN"

        port_ret = _port_return(
            cur_weights, row, gsec_now, prev_gsec,
            mom_sig=mom_sig_val, macro_regime=macro_regime,
        )
        bm_ret = float(row["nsei_ret"])

        port_value *= (1 + port_ret)
        bm_value   *= (1 + bm_ret)

        # Drift
        mom_ret    = row.get("mom_ret",    np.nan)
        junior_ret = row.get("junior_ret", np.nan)
        lowvol_ret = row.get("lowvol_ret", np.nan)
        if mom_sig_val >= 0:
            eq_ret_actual = (0.70 * mom_ret + 0.30 * junior_ret
                             if pd.notna(mom_ret) and pd.notna(junior_ret)
                             else mom_ret if pd.notna(mom_ret) else row["nsei_ret"])
        elif macro_regime == "REFLATION":
            eq_ret_actual = (0.60 * lowvol_ret + 0.40 * junior_ret
                             if pd.notna(lowvol_ret) and pd.notna(junior_ret)
                             else lowvol_ret if pd.notna(lowvol_ret) else row["nsei_ret"])
        else:
            eq_ret_actual = junior_ret if pd.notna(junior_ret) else row["nsei_ret"]

        cur_weights = _drift_weights(
            cur_weights,
            {"equity": eq_ret_actual, "debt": LIQUID_RET, "gold": row["gold_ret"]},
        )

        records.append({
            "date":         date,
            "value":        round(port_value, 2),
            "bm_value":     round(bm_value,   2),
            "ret":          round(port_ret,    6),
            "bm_ret":       round(bm_ret,      6),
            "equity_w":     round(result.equity, 4),
            "macro_regime": macro_regime,
            "nifty_ret":    round(bm_ret, 6),
        })

        prev_gsec = gsec_now

    df = pd.DataFrame(records).set_index("date")
    df.attrs["rebal_count"] = rebal_count
    df.attrs["total_cost"]  = round(total_cost, 2)
    df.attrs["label"]       = label
    print(f"  [{label:12s}]  {len(df)} months | {rebal_count} rebalances | "
          f"₹{total_cost:,.0f} costs | final ₹{df['value'].iloc[-1]:,.0f}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def _metrics(df: pd.DataFrame) -> dict:
    r      = df["ret"].dropna()
    cagr   = round(_cagr(r) * 100, 2)
    sharpe = round(_sharpe(r), 3)
    maxdd  = round(_max_drawdown(r) * 100, 2)
    calmar = round(cagr / abs(maxdd), 2) if maxdd != 0 else float("nan")
    return {"CAGR": cagr, "Sharpe": sharpe, "MaxDD": maxdd, "Calmar": calmar}


def _regime_dist(df: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {"GOLDILOCKS": 0, "REFLATION": 0,
                               "STAGFLATION": 0, "DEFLATION": 0, "UNKNOWN": 0}
    for r in df["macro_regime"]:
        counts[str(r)] = counts.get(str(r), 0) + 1
    return counts


def _disagreement_analysis(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
) -> dict:
    """Find months where Model A and B disagree on regime."""
    common = df_a.index.intersection(df_b.index)
    a_reg  = df_a.loc[common, "macro_regime"]
    b_reg  = df_b.loc[common, "macro_regime"]
    nifty  = df_a.loc[common, "nifty_ret"]

    disagree_mask = a_reg != b_reg
    n_disagree    = int(disagree_mask.sum())

    # Year breakdown
    year_counts: dict[int, int] = {}
    for date in common[disagree_mask]:
        y = date.year
        year_counts[y] = year_counts.get(y, 0) + 1

    # B=STAGFLATION, A=REFLATION months
    stag_vs_refla = (b_reg == "STAGFLATION") & (a_reg == "REFLATION")
    n_stag_refla  = int(stag_vs_refla.sum())
    avg_nifty_stag_refla = (
        float(nifty[stag_vs_refla].mean() * 100)
        if n_stag_refla > 0 else float("nan")
    )

    return {
        "n_disagree":           n_disagree,
        "year_counts":          year_counts,
        "n_b_stag_a_refla":     n_stag_refla,
        "avg_nifty_b_stag_a_refla": avg_nifty_stag_refla,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    sep  = "═" * 66
    line = "─" * 66

    print(f"\n{sep}")
    print("  SPEC 04 — IIP EXPERIMENT: GDP vs IIP REGIME DETECTION")
    print(f"  Period: 2015–2026  |  Frequency: quarterly  |  Capital: ₹10L")
    print(sep)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("\nLoading data …")
    data = build_dataset()

    iip_series = loaders.iip()
    print(f"  ✓ IIP: {len(iip_series)} months, latest={iip_series.index[-1].date()}")

    # ── 2. Run both backtests ─────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  RUNNING BACKTESTS")
    print(sep)
    df_a = _run_experiment_backtest("GDP model (A)", data, iip_series=None)
    df_b = _run_experiment_backtest("IIP model (B)", data, iip_series=iip_series)

    # ── 3. Metrics ────────────────────────────────────────────────────────────
    ma = _metrics(df_a)
    mb = _metrics(df_b)

    print(f"\n{sep}")
    print("  PERFORMANCE COMPARISON")
    print(sep)
    hdr = f"  {'Metric':<10}  {'GDP model (A)':>14}  {'IIP model (B)':>14}  {'Difference':>12}"
    print(hdr)
    print(f"  {line[:62]}")
    for key, fmt in [("CAGR", "{:.2f}%"), ("Sharpe", "{:.3f}"),
                     ("MaxDD", "{:.2f}%"), ("Calmar", "{:.2f}")]:
        va   = ma[key]
        vb   = mb[key]
        diff = vb - va
        sign = "+" if diff >= 0 else ""
        suffix = "%" if key in ("CAGR", "MaxDD") else ""
        print(f"  {key:<10}  {fmt.format(va):>14}  {fmt.format(vb):>14}  "
              f"{sign}{diff:>+.3f}{suffix if key not in ('CAGR','MaxDD') else ''}")

    # ── 4. Regime distribution ────────────────────────────────────────────────
    dist_a = _regime_dist(df_a)
    dist_b = _regime_dist(df_b)
    n      = len(df_a)

    print(f"\n{sep}")
    print("  REGIME DISTRIBUTION")
    print(sep)
    print(f"  {'Regime':<12}  {'GDP months (%)':>16}  {'IIP months (%)':>16}")
    print(f"  {line[:50]}")
    for regime in ("GOLDILOCKS", "REFLATION", "STAGFLATION", "DEFLATION", "UNKNOWN"):
        ca = dist_a.get(regime, 0)
        cb = dist_b.get(regime, 0)
        print(f"  {regime:<12}  {ca:>4}  ({ca/n*100:4.1f}%)       "
              f"{cb:>4}  ({cb/n*100:4.1f}%)")

    # ── 5. Disagreement analysis ──────────────────────────────────────────────
    dis = _disagreement_analysis(df_a, df_b)
    print(f"\n{sep}")
    print("  REGIME DISAGREEMENT ANALYSIS")
    print(sep)
    print(f"  Total disagreement months : {dis['n_disagree']}  "
          f"({dis['n_disagree']/n*100:.1f}% of all months)")
    print(f"  By year:")
    for year in sorted(dis["year_counts"]):
        print(f"    {year}: {dis['year_counts'][year]} months")

    n_sr  = dis["n_b_stag_a_refla"]
    avg_n = dis["avg_nifty_b_stag_a_refla"]
    print(f"\n  B=STAGFLATION, A=REFLATION months : {n_sr}")
    if n_sr > 0:
        direction = "negative — IIP was cautiously correct" if avg_n < 0 else \
                    "positive — IIP was overly cautious (missed rally)"
        print(f"  Avg Nifty return those months     : {avg_n:+.2f}%/mo  ({direction})")
    else:
        print("  (no such months)")

    # ── 6. Decision rule ──────────────────────────────────────────────────────
    diff_sharpe = mb["Sharpe"] - ma["Sharpe"]
    print(f"\n{sep}")
    print("  DECISION")
    print(sep)
    print(f"  Sharpe difference (IIP − GDP) : {diff_sharpe:+.3f}")
    if diff_sharpe > 0.05:
        verdict = ("IIP WINS — recommend replacing GDP in tactical_model.py\n"
                   "  IIP delivers meaningfully better risk-adjusted returns.")
    elif diff_sharpe < -0.05:
        verdict = ("GDP WINS — IIP over-detects STAGFLATION, hurts CAGR.\n"
                   "  Keep annual GDP in tactical_model.py.")
    else:
        verdict = ("NEUTRAL — IIP adds regime granularity but similar performance.\n"
                   "  Consider keeping GDP for stability.")
    print(f"  Verdict: {verdict}")
    print(sep)

    # ── 7. Save JSON ──────────────────────────────────────────────────────────
    output = {
        "metrics_gdp": ma,
        "metrics_iip": mb,
        "diff_sharpe": round(diff_sharpe, 3),
        "verdict":     verdict.split("\n")[0],
        "regime_dist_gdp": dist_a,
        "regime_dist_iip": dist_b,
        "disagreement": {
            "n_total":              dis["n_disagree"],
            "by_year":              dis["year_counts"],
            "n_b_stag_a_refla":     dis["n_b_stag_a_refla"],
            "avg_nifty_stag_refla": round(avg_n, 3) if n_sr > 0 else None,
        },
    }
    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved → {OUT_PATH}\n")
