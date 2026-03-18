"""
research/walk_forward.py
========================
Out-of-sample walk-forward validation of v1 TacticalModel (upgraded / institutional).

Fold structure : 3-year rolling train window, 1-year test window, slide 1 year.
What gets tuned: z-score lookback for ERP and DY_Spread signals (36/48/60/72 months).
                 Everything else (weights, regime thresholds, allocations) is FIXED.
Output         : Terminal table + reports/csv/walk_forward_results.json

Run:  python research/walk_forward.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── path setup ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BASE_DIR))

from allocation.full_backtest_comparison import (
    DRIFT_BREACH_THRESHOLD,
    LIQUID_RET,
    RF_MONTHLY,
    build_dataset,
    _drift_weights,
    _port_return,
    _cagr,
    _sharpe,
    _max_drawdown,
)
from allocation.tactical_model import TacticalModel, TacticalSignals

OUT_DIR = BASE_DIR / "reports" / "csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "walk_forward_results.json"

# ── fold configuration ─────────────────────────────────────────────────────────
FULL_START    = pd.Timestamp("2015-01-01")
FULL_END      = pd.Timestamp("2026-03-01")
TRAIN_YEARS   = 3
TEST_YEARS    = 1
LOOKBACKS     = [36, 48, 60, 72]   # months to try on training window
FREQUENCY     = "quarterly"

FOLDS: list[dict] = []
for i in range(9):
    train_start = FULL_START + pd.DateOffset(years=i * TEST_YEARS)
    train_end   = train_start + pd.DateOffset(years=TRAIN_YEARS) - pd.DateOffset(days=1)
    test_start  = train_end  + pd.DateOffset(days=1)
    test_end    = min(test_start + pd.DateOffset(years=TEST_YEARS) - pd.DateOffset(days=1),
                      FULL_END)
    if test_start > FULL_END:
        break
    FOLDS.append({
        "fold":         i + 1,
        "train_start":  train_start,
        "train_end":    train_end,
        "test_start":   test_start,
        "test_end":     test_end,
    })


# ══════════════════════════════════════════════════════════════════════════════
# SIGNAL BUILDER — varies z-score lookback without touching tactical_model.py
# ══════════════════════════════════════════════════════════════════════════════

def _build_signals_lb(
    row:         pd.Series,
    date:        pd.Timestamp,
    pe_full:     pd.Series,
    dy_series:   pd.Series,
    cpi_series:  pd.Series | None,
    gsec_full:   pd.Series,
    gdp_series:  pd.Series | None,
    lb:          int,
    vix_monthly: pd.Series | None = None,
    repo_series: pd.Series | None = None,
) -> TacticalSignals:
    """Build TacticalSignals with history truncated to `lb` months for z-score signals.

    _erp_zscore()       internally does erp_hist.iloc[-60:] on pe_history / gsec_history.
    _dy_spread_zscore() internally does spread_hist.iloc[-60:] on gsec_history / div_yield_history.

    By passing .iloc[-lb:] of each history, we force the effective lookback window
    to min(60, lb) = lb (for lb ≤ 60) without editing tactical_model.py.
    CPI and GDP are intentionally NOT truncated — regime detection needs full history.
    """
    vix_val = float(row["vix_close"]) if pd.notna(row.get("vix_close")) else None

    # DY: 1-month lag (same as _build_upgraded_signals)
    prev_me      = date - pd.offsets.MonthEnd(1)
    dy_hist_full = dy_series.loc[:prev_me] if not dy_series.loc[:prev_me].empty else None
    dy_hist      = dy_hist_full.iloc[-lb:] if dy_hist_full is not None else None
    dy_now       = float(dy_hist_full.iloc[-1]) if dy_hist_full is not None and len(dy_hist_full) > 0 else None

    # CPI: full history (used for regime trend, not z-score)
    cpi_hist = cpi_series.loc[:date] if cpi_series is not None else None

    # PE + G-Sec: truncated to lb months
    pe_hist_lb   = pe_full.loc[:date].iloc[-lb:]
    gsec_hist_lb = gsec_full.loc[:date].iloc[-lb:]

    vix_hist = vix_monthly.loc[:date] if vix_monthly is not None else None
    repo_now = float(row["RBI_Repo"]) if pd.notna(row.get("RBI_Repo")) else None

    return TacticalSignals(
        nifty_pe          = float(row["Nifty_PE"]),
        gsec_yield_pct    = float(row["GSec_Yield"]),
        nifty_series      = row["nsei_daily"],
        gold_series       = row["gold_daily"],
        pe_history        = pe_hist_lb,
        vix_value         = vix_val,
        div_yield_pct     = dy_now,
        div_yield_history = dy_hist.to_frame().iloc[:, 0] if dy_hist is not None else None,
        cpi_history       = cpi_hist,
        gsec_history      = gsec_hist_lb,
        gdp_history       = gdp_series,
        vix_history       = vix_hist,
        rbi_repo_pct      = repo_now,
    )


# ══════════════════════════════════════════════════════════════════════════════
# CORE BACKTEST LOOP (slice of monthly data, one lookback)
# ══════════════════════════════════════════════════════════════════════════════

def _run_fold_backtest(
    monthly_slice: pd.DataFrame,
    data:          dict,
    lb:            int,
) -> pd.DataFrame:
    """Run the upgraded model over monthly_slice with a fixed z-score lookback lb.

    Mirrors run_backtest('upgraded', ...) from full_backtest_comparison.py
    but with lookback-truncated history. No output to console.
    Returns DataFrame with columns: ret, macro_regime, rebalanced.
    """
    pe_full     = data["pe_series"]
    dy_series   = data["dy_series"]
    cpi_series  = data["cpi_series"]
    gsec_full   = data["gsec_series"]
    gdp_series  = data["gdp_series"]
    vix_monthly = data.get("vix_monthly")
    repo_series = data.get("repo_series")

    model = TacticalModel(institutional_grade=True, rebalance_frequency=FREQUENCY)

    # Initialise weights from first month of slice
    first_row  = monthly_slice.iloc[0]
    first_date = monthly_slice.index[0]
    init_sig   = _build_signals_lb(
        first_row, first_date, pe_full, dy_series,
        cpi_series, gsec_full, gdp_series, lb,
        vix_monthly=vix_monthly, repo_series=repo_series,
    )
    init_result = model.allocate(init_sig)
    cur_weights = {
        "equity": init_result.equity,
        "debt":   init_result.debt,
        "gold":   init_result.gold,
    }
    if init_result.liquid_weight is not None:
        cur_weights["liquid"] = init_result.liquid_weight
        cur_weights["gilt"]   = init_result.gilt_weight or 0.0

    last_rebal  = None
    prev_gsec: float | None = None
    records: list[dict] = []

    for date, row in monthly_slice.iterrows():
        gsec_now = float(row["GSec_Yield"])

        sig    = _build_signals_lb(
            row, date, pe_full, dy_series,
            cpi_series, gsec_full, gdp_series, lb,
            vix_monthly=vix_monthly, repo_series=repo_series,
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
            cur_weights = target
            if result.liquid_weight is not None:
                cur_weights["liquid"] = result.liquid_weight
                cur_weights["gilt"]   = result.gilt_weight or 0.0
            last_rebal = date

        mom_sig_val  = int(result.signal_breakdown.get("dual_momentum", 0))
        macro_regime = result.macro_regime or "UNKNOWN"

        port_ret = _port_return(
            cur_weights, row, gsec_now, prev_gsec,
            mom_sig=mom_sig_val, macro_regime=macro_regime,
        )

        # Drift weights
        mom_ret    = row.get("mom_ret",    np.nan)
        junior_ret = row.get("junior_ret", np.nan)
        lowvol_ret = row.get("lowvol_ret", np.nan)
        if mom_sig_val >= 0:
            eq_actual = (0.70 * mom_ret + 0.30 * junior_ret
                         if pd.notna(mom_ret) and pd.notna(junior_ret)
                         else mom_ret if pd.notna(mom_ret)
                         else row["nsei_ret"])
        elif macro_regime == "REFLATION":
            eq_actual = (0.60 * lowvol_ret + 0.40 * junior_ret
                         if pd.notna(lowvol_ret) and pd.notna(junior_ret)
                         else lowvol_ret if pd.notna(lowvol_ret)
                         else row["nsei_ret"])
        else:
            eq_actual = junior_ret if pd.notna(junior_ret) else row["nsei_ret"]

        cur_weights = _drift_weights(
            cur_weights,
            {"equity": eq_actual, "debt": LIQUID_RET, "gold": row["gold_ret"]},
        )

        records.append({
            "date":         date,
            "ret":          port_ret,
            "macro_regime": macro_regime,
            "rebalanced":   do_rebal,
        })
        prev_gsec = gsec_now

    df = pd.DataFrame(records).set_index("date")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# LOOKBACK SELECTION (training window)
# ══════════════════════════════════════════════════════════════════════════════

def _select_lookback(
    monthly:     pd.DataFrame,
    data:        dict,
    train_start: pd.Timestamp,
    train_end:   pd.Timestamp,
) -> tuple[int, dict[int, float]]:
    """Try each candidate lookback on the training window; return the one with highest Sharpe."""
    train_slice = monthly.loc[train_start:train_end]
    if len(train_slice) < 6:
        return 60, {lb: float("nan") for lb in LOOKBACKS}

    sharpes: dict[int, float] = {}
    for lb in LOOKBACKS:
        try:
            df     = _run_fold_backtest(train_slice, data, lb)
            sharpes[lb] = _sharpe(df["ret"])
        except Exception:
            sharpes[lb] = float("nan")

    best = max(sharpes, key=lambda k: sharpes[k] if not np.isnan(sharpes[k]) else -999)
    return best, sharpes


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    bar = "=" * 78

    print(f"\n{bar}")
    print("  WALK-FORWARD OUT-OF-SAMPLE VALIDATION — v1 TacticalModel")
    print(f"  Folds: {len(FOLDS)}   Train: {TRAIN_YEARS}yr   Test: {TEST_YEARS}yr   "
          f"Lookbacks tried: {LOOKBACKS}m   Freq: {FREQUENCY}")
    print(bar)

    # ── 1. Build dataset once ─────────────────────────────────────────────────
    print("\nBuilding dataset …")
    data    = build_dataset()
    monthly = data["monthly"]

    # ── 2. Walk-forward loop ──────────────────────────────────────────────────
    fold_results: list[dict] = []

    for fold_cfg in FOLDS:
        f           = fold_cfg["fold"]
        train_start = fold_cfg["train_start"]
        train_end   = fold_cfg["train_end"]
        test_start  = fold_cfg["test_start"]
        test_end    = fold_cfg["test_end"]

        train_label = f"{train_start.strftime('%Y-%m')}–{train_end.strftime('%Y-%m')}"
        test_label  = f"{test_start.strftime('%Y-%m')}–{test_end.strftime('%Y-%m')}"

        print(f"\n  Fold {f}: train={train_label}  test={test_label}")

        # Select optimal lookback on training window
        print(f"    selecting lookback …", end="", flush=True)
        opt_lb, lb_sharpes = _select_lookback(monthly, data, train_start, train_end)
        lb_str = "  ".join(f"lb{k}={v:+.2f}" for k, v in lb_sharpes.items()
                           if not np.isnan(v))
        print(f" → {opt_lb}m  [{lb_str}]")

        # Run test window with optimal lookback
        test_slice = monthly.loc[test_start:test_end]
        if test_slice.empty:
            print(f"    ⚠ test window empty — skipping")
            continue

        test_df = _run_fold_backtest(test_slice, data, opt_lb)

        cagr  = _cagr(test_df["ret"])
        sharpe = _sharpe(test_df["ret"])
        mdd   = _max_drawdown(test_df["ret"])
        rebals = int(test_df["rebalanced"].sum())

        # Dominant regime in test window
        regime_counts  = test_df["macro_regime"].value_counts()
        dom_regime     = regime_counts.idxmax() if not regime_counts.empty else "UNKNOWN"

        n_train_months = len(monthly.loc[train_start:train_end])
        n_test_months  = len(test_df)

        fold_results.append({
            "fold":          f,
            "train_start":   train_start.strftime("%Y-%m"),
            "train_end":     train_end.strftime("%Y-%m"),
            "test_start":    test_start.strftime("%Y-%m"),
            "test_end":      test_end.strftime("%Y-%m"),
            "n_train_months": n_train_months,
            "n_test_months":  n_test_months,
            "opt_lookback":  opt_lb,
            "lb_sharpes":    {str(k): round(v, 4) if not np.isnan(v) else None
                              for k, v in lb_sharpes.items()},
            "cagr":          round(cagr   * 100, 2),
            "sharpe":        round(sharpe, 3),
            "max_dd":        round(mdd    * 100, 2),
            "n_rebalances":  rebals,
            "dom_regime":    dom_regime,
        })

    # ── 3. Print fold table ───────────────────────────────────────────────────
    if not fold_results:
        print("\nNo folds completed.")
        return

    print(f"\n\n{bar}")
    print("  FOLD-BY-FOLD RESULTS (out-of-sample test windows only)")
    print(bar)

    # Header
    hdr = (
        f"  {'Fold':>4}  {'Train period':<17}  {'Test period':<17}  "
        f"{'Opt LB':>6}  {'CAGR':>7}  {'Sharpe':>7}  {'MaxDD':>7}  "
        f"{'Rebals':>6}  {'Dom. regime':<14}"
    )
    print(hdr)
    print("  " + "-" * 95)

    for r in fold_results:
        sharpe_str = f"{r['sharpe']:>7.2f}" if not np.isnan(r["sharpe"]) else "    n/a"
        print(
            f"  {r['fold']:>4}  "
            f"{r['train_start']}—{r['train_end']:<6}  "
            f"{r['test_start']}—{r['test_end']:<6}  "
            f"{r['opt_lookback']:>4}m  "
            f"{r['cagr']:>6.1f}%  "
            f"{sharpe_str}  "
            f"{r['max_dd']:>6.1f}%  "
            f"{r['n_rebalances']:>6}  "
            f"{r['dom_regime']:<14}"
        )

    # ── 4. Summary statistics ─────────────────────────────────────────────────
    cagrs   = [r["cagr"]   for r in fold_results]
    sharpes = [r["sharpe"] for r in fold_results if not np.isnan(r["sharpe"])]
    mdds    = [r["max_dd"] for r in fold_results]

    mean_cagr   = float(np.mean(cagrs))
    std_cagr    = float(np.std(cagrs, ddof=1)) if len(cagrs) > 1 else float("nan")
    min_cagr    = float(np.min(cagrs))
    max_cagr    = float(np.max(cagrs))
    mean_sharpe = float(np.mean(sharpes)) if sharpes else float("nan")
    mean_mdd    = float(np.mean(mdds))

    min_fold = fold_results[int(np.argmin(cagrs))]
    max_fold = fold_results[int(np.argmax(cagrs))]

    print(f"\n{bar}")
    print("  SUMMARY STATISTICS (across all test folds)")
    print(bar)
    print(f"  Mean OOS CAGR         : {mean_cagr:+.1f}%")
    print(f"  Std dev OOS CAGR      : {std_cagr:.1f}%  (consistency measure)")
    print(f"  Min OOS CAGR          : {min_cagr:+.1f}%  "
          f"(Fold {min_fold['fold']}: test {min_fold['test_start']}–{min_fold['test_end']})")
    print(f"  Max OOS CAGR          : {max_cagr:+.1f}%  "
          f"(Fold {max_fold['fold']}: test {max_fold['test_start']}–{max_fold['test_end']})")
    print(f"  Mean OOS Sharpe       : {mean_sharpe:+.2f}")
    print(f"  Mean OOS Max Drawdown : {mean_mdd:+.1f}%")

    # ── 5. Verdict ────────────────────────────────────────────────────────────
    print(f"\n{bar}")
    print("  VERDICT")
    print(bar)
    if mean_cagr >= 14.0:
        verdict = "PASS — alpha is real"
    elif mean_cagr >= 10.0:
        verdict = "MARGINAL — real but modest overfitting"
    else:
        verdict = "FAIL — model is overfit to 2015–2026 bull run"
    print(f"  Mean OOS CAGR = {mean_cagr:.1f}%  →  {verdict}")
    print(bar)

    # ── 6. Save JSON ──────────────────────────────────────────────────────────
    output = {
        "config": {
            "full_start":    str(FULL_START.date()),
            "full_end":      str(FULL_END.date()),
            "train_years":   TRAIN_YEARS,
            "test_years":    TEST_YEARS,
            "lookbacks_tried": LOOKBACKS,
            "frequency":     FREQUENCY,
            "n_folds":       len(fold_results),
        },
        "folds": fold_results,
        "summary": {
            "mean_oos_cagr_pct":    round(mean_cagr,   2),
            "std_oos_cagr_pct":     round(std_cagr,    2) if not np.isnan(std_cagr) else None,
            "min_oos_cagr_pct":     round(min_cagr,    2),
            "max_oos_cagr_pct":     round(max_cagr,    2),
            "mean_oos_sharpe":      round(mean_sharpe, 3) if not np.isnan(mean_sharpe) else None,
            "mean_oos_max_dd_pct":  round(mean_mdd,    2),
            "verdict":              verdict,
        },
    }

    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n  Saved → {OUT_PATH.relative_to(BASE_DIR)}\n")


if __name__ == "__main__":
    main()
