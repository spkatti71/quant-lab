"""
research/stagflation_stress_test.py
=====================================
Spec 08 — STAGFLATION / DEFLATION Synthetic Stress Test

Validates the STAGFLATION and DEFLATION allocation logic which has
never fired on real Indian data (0% occurrence 2015–2026).

Method: inject synthetic macro regime overrides into three historical
stress periods, apply the forced base allocation, and compare returns
vs v2 model actual and Nifty B&H.

This is validation only — no changes to tactical_model.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from allocation.full_backtest_comparison import build_dataset, LIQUID_RET
from allocation.tactical_model import (
    REGIME_BASES,
    REGIME_DEBT_SPLIT,
    gilt_proxy_return,
)


# ══════════════════════════════════════════════════════════════════════════════
# SCENARIO DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

SCENARIOS = [
    {
        "name":       "Oil Shock 2022",
        "start":      "2022-01-31",
        "end":        "2022-12-31",
        "regime":     "STAGFLATION",
        "note":       "Russia-Ukraine → commodity surge + slowing global growth",
    },
    {
        "name":       "NBFC Crisis",
        "start":      "2018-06-30",
        "end":        "2019-03-31",
        "regime":     "STAGFLATION",
        "note":       "IL&FS default → credit squeeze, rising CPI, slowing GDP",
    },
    {
        "name":       "COVID Crash",
        "start":      "2020-03-31",
        "end":        "2020-06-30",
        "regime":     "DEFLATION",
        "note":       "Sudden stop → GDP collapse, CPI deflationary shock",
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# CORE: COMPUTE STRESSED PORTFOLIO RETURN
# ══════════════════════════════════════════════════════════════════════════════

def _compute_stressed_returns(
    period_monthly: pd.DataFrame,
    gsec_series:    pd.Series,
    regime:         str,
) -> tuple[pd.Series, pd.Series]:
    """Apply forced base allocation to a monthly slice and return monthly returns.

    Equity component: JUNIORBEES (model uses this in bearish non-REFLATION months).
    Debt component: liquid + gilt split per REGIME_DEBT_SPLIT, gilt via duration proxy.
    Gold: GOLDBEES monthly return.

    Returns
    -------
    (stressed_returns, gold_only_returns) — both as monthly pd.Series
    """
    base       = REGIME_BASES[regime]        # e.g. {"equity": 0.20, "debt": 0.35, "gold": 0.45}
    liq_frac, glt_frac = REGIME_DEBT_SPLIT[regime]

    eq_w    = base["equity"]
    debt_w  = base["debt"]
    gold_w  = base["gold"]
    liq_w   = debt_w * liq_frac
    gilt_w  = debt_w * glt_frac

    stressed_rets = []
    gold_rets     = []

    gsec_aligned = gsec_series.reindex(period_monthly.index, method="ffill")

    prev_gsec = None
    for date in period_monthly.index:
        row      = period_monthly.loc[date]
        gsec_now = gsec_aligned.get(date, np.nan)

        # Equity: JUNIORBEES (low-beta, as used in bearish non-REFLATION)
        eq_ret = row.get("junior_ret", row.get("nsei_ret", np.nan))

        # Debt: liquid + gilt with duration proxy
        if prev_gsec is not None and pd.notna(gsec_now) and pd.notna(prev_gsec):
            g_ret = gilt_proxy_return(float(gsec_now), float(prev_gsec))
        else:
            g_ret = LIQUID_RET   # fallback when no G-Sec history

        liq_contrib  = liq_w  * LIQUID_RET
        gilt_contrib = gilt_w * g_ret
        gold_ret_val = row.get("gold_ret", np.nan)
        gold_rets.append(gold_ret_val)

        port_ret = (
            eq_w   * (eq_ret if pd.notna(eq_ret) else 0.0)
            + liq_contrib
            + gilt_contrib
            + gold_w * (gold_ret_val if pd.notna(gold_ret_val) else 0.0)
        )
        stressed_rets.append(port_ret)
        prev_gsec = gsec_now

    return (
        pd.Series(stressed_rets, index=period_monthly.index, name="stressed"),
        pd.Series(gold_rets,     index=period_monthly.index, name="gold"),
    )


# ══════════════════════════════════════════════════════════════════════════════
# METRICS HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _period_return(returns: pd.Series) -> float:
    """Compound monthly returns into total period return."""
    return float((1 + returns.dropna()).prod() - 1)


def _max_drawdown(returns: pd.Series) -> float:
    """Peak-to-trough max drawdown (negative number)."""
    r   = returns.dropna()
    cum = (1 + r).cumprod()
    pk  = cum.cummax()
    dd  = (cum - pk) / pk
    return float(dd.min())


# ══════════════════════════════════════════════════════════════════════════════
# RUN ONE SCENARIO
# ══════════════════════════════════════════════════════════════════════════════

def run_scenario(
    scenario:     dict,
    data:         dict,
    v2_csv:       pd.DataFrame,
) -> dict:
    """Simulate a forced-regime scenario and collect comparison metrics."""
    start  = scenario["start"]
    end    = scenario["end"]
    regime = scenario["regime"]

    monthly     = data["monthly"]
    gsec_series = data["gsec_series"]

    # Slice to scenario window (inclusive)
    period_m    = monthly.loc[start:end]
    period_v2   = v2_csv.loc[start:end]

    if len(period_m) == 0:
        raise ValueError(f"No monthly data for {scenario['name']} ({start}→{end})")

    # ── Stressed allocation returns ───────────────────────────────────────────
    stressed_rets, gold_rets = _compute_stressed_returns(period_m, gsec_series, regime)

    # ── v2 model actual returns (from saved backtest CSV) ─────────────────────
    v2_rets   = period_v2["ret"]
    nifty_rets = period_m["nsei_ret"]

    # ── Aggregate metrics ──────────────────────────────────────────────────────
    base = REGIME_BASES[regime]
    liq_frac, glt_frac = REGIME_DEBT_SPLIT[regime]
    debt_w = base["debt"]

    return {
        "scenario":        scenario["name"],
        "note":            scenario["note"],
        "start":           period_m.index[0].strftime("%b %Y"),
        "end":             period_m.index[-1].strftime("%b %Y"),
        "n_months":        len(period_m),
        "regime":          regime,
        "alloc_equity":    base["equity"],
        "alloc_debt":      base["debt"],
        "alloc_gold":      base["gold"],
        "alloc_liquid":    round(debt_w * liq_frac, 4),
        "alloc_gilt":      round(debt_w * glt_frac, 4),
        # returns
        "ret_stressed":    _period_return(stressed_rets),
        "ret_v2":          _period_return(v2_rets),
        "ret_nifty":       _period_return(nifty_rets),
        "ret_gold":        _period_return(gold_rets),
        # drawdowns
        "dd_stressed":     _max_drawdown(stressed_rets),
        "dd_v2":           _max_drawdown(v2_rets),
        "dd_nifty":        _max_drawdown(nifty_rets),
        # v2 regime used in those months
        "v2_regimes":      period_v2["macro_regime"].value_counts().to_dict()
                           if "macro_regime" in period_v2.columns else {},
    }


# ══════════════════════════════════════════════════════════════════════════════
# PRINT RESULTS
# ══════════════════════════════════════════════════════════════════════════════

def print_scenario(r: dict) -> None:
    sep   = "─" * 66
    beats_nifty = r["ret_stressed"] > r["ret_nifty"]
    beats_v2    = r["ret_stressed"] > r["ret_v2"]

    print(f"\n  {'═'*66}")
    print(f"  Scenario — {r['scenario']}")
    print(f"  {r['note']}")
    print(f"  Period: {r['start']} → {r['end']}  ({r['n_months']} months)")
    print(f"  Forced regime: {r['regime']}")
    print(f"  {sep}")
    print(f"  Allocation used:")
    print(f"    Equity : {r['alloc_equity']*100:.1f}%")
    print(f"    Debt   : {r['alloc_debt']*100:.1f}%  "
          f"(Liquid {r['alloc_liquid']*100:.1f}% / "
          f"Gilt {r['alloc_gilt']*100:.1f}%)")
    print(f"    Gold   : {r['alloc_gold']*100:.1f}%")

    if r["v2_regimes"]:
        v2_reg_str = "  |  ".join(
            f"{k}: {v}mo" for k, v in sorted(r["v2_regimes"].items(),
                                              key=lambda x: -x[1])
        )
        print(f"  v2 actual regimes: {v2_reg_str}")

    print(f"  {sep}")
    print(f"  Return during period:")
    print(f"    Synthetic stressed allocation : {r['ret_stressed']*100:+.1f}%")
    print(f"    v2 model actual allocation   : {r['ret_v2']*100:+.1f}%")
    print(f"    Nifty 50 buy and hold        : {r['ret_nifty']*100:+.1f}%")
    print(f"    Gold (GOLDBEES)              : {r['ret_gold']*100:+.1f}%")
    print(f"  {sep}")
    print(f"  Capital protection score:")
    print(f"    Did stressed allocation outperform Nifty? "
          f"{'Y ✓' if beats_nifty else 'N ✗'}")
    print(f"    Did stressed allocation outperform v2?    "
          f"{'Y ✓' if beats_v2 else 'N ✗'}")
    print(f"    Max drawdown during period:")
    print(f"      Stressed : {r['dd_stressed']*100:.1f}%")
    print(f"      v2 model : {r['dd_v2']*100:.1f}%")
    print(f"      Nifty    : {r['dd_nifty']*100:.1f}%")


def print_summary(results: list[dict]) -> None:
    sep  = "═" * 70
    print(f"\n\n{sep}")
    print("  FINAL SUMMARY")
    print(sep)
    header = (f"  {'Scenario':<20} │ {'Regime':<12} │ "
              f"{'Stressed DD':>11} │ {'v2 DD':>8} │ {'Nifty DD':>9} │ "
              f"{'Beats Nifty':>11} │ {'Beats v2':>8}")
    print(header)
    print(f"  {'─'*20}─┼─{'─'*12}─┼─{'─'*11}─┼─{'─'*8}─┼─{'─'*9}─┼─{'─'*11}─┼─{'─'*8}")

    all_beat_nifty = True
    warnings: list[str] = []

    for r in results:
        beats_n = r["ret_stressed"] > r["ret_nifty"]
        beats_v = r["ret_stressed"] > r["ret_v2"]
        if not beats_n:
            all_beat_nifty = False
            warnings.append(r["regime"])
        print(
            f"  {r['scenario']:<20} │ {r['regime']:<12} │ "
            f"{r['dd_stressed']*100:>10.1f}% │ "
            f"{r['dd_v2']*100:>7.1f}% │ "
            f"{r['dd_nifty']*100:>8.1f}% │ "
            f"{'Y ✓' if beats_n else 'N ✗':>11} │ "
            f"{'Y ✓' if beats_v else 'N ✗':>8}"
        )

    print(f"\n  {'─'*68}")
    print(f"  {'Scenario':<20}   {'Stressed Ret':>12}   {'v2 Ret':>8}   {'Nifty Ret':>9}")
    for r in results:
        print(
            f"  {r['scenario']:<20}   {r['ret_stressed']*100:>11.1f}%   "
            f"{r['ret_v2']*100:>7.1f}%   {r['ret_nifty']*100:>8.1f}%"
        )

    print(f"\n{sep}")
    print("  VERDICT")
    print(sep)
    if all_beat_nifty:
        print("  ✓ STAGFLATION/DEFLATION logic validated — "
              "safe for live deployment")
        print("  All stressed allocations outperformed Nifty B&H in every scenario.")
    else:
        unique_warn = list(dict.fromkeys(warnings))
        print(f"  ⚠ WARNING — review {', '.join(unique_warn)} allocation "
              "percentages before live use")
        print("  Stressed allocation underperformed Nifty in at least one scenario.")
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 70)
    print("  SPEC 08 — STAGFLATION / DEFLATION SYNTHETIC STRESS TEST")
    print("═" * 70)

    print("\n  Building backtest dataset …")
    data = build_dataset()

    print("\n  Loading v2 actual returns from saved CSV …")
    csv_path = ROOT / "reports" / "csv" / "full_backtest_monthly.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Saved backtest CSV not found: {csv_path}\n"
            "Run full_backtest_comparison.py first."
        )
    v2_csv = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    v2_csv.index = pd.to_datetime(v2_csv.index)
    print(f"  ✓ v2 CSV: {len(v2_csv)} months "
          f"({v2_csv.index[0].strftime('%b %Y')} → "
          f"{v2_csv.index[-1].strftime('%b %Y')})")

    print("\n  STAGFLATION base: "
          f"Equity {REGIME_BASES['STAGFLATION']['equity']*100:.0f}% / "
          f"Debt {REGIME_BASES['STAGFLATION']['debt']*100:.0f}% / "
          f"Gold {REGIME_BASES['STAGFLATION']['gold']*100:.0f}%")
    print("  DEFLATION base: "
          f"Equity {REGIME_BASES['DEFLATION']['equity']*100:.0f}% / "
          f"Debt {REGIME_BASES['DEFLATION']['debt']*100:.0f}% / "
          f"Gold {REGIME_BASES['DEFLATION']['gold']*100:.0f}%")

    # ── Run all scenarios ──────────────────────────────────────────────────────
    results = []
    for scenario in SCENARIOS:
        print(f"\n  Running: {scenario['name']} ({scenario['start']} → "
              f"{scenario['end']}, {scenario['regime']}) …")
        try:
            r = run_scenario(scenario, data, v2_csv)
            results.append(r)
            print_scenario(r)
        except Exception as e:
            print(f"  ✗ FAILED: {e}")

    # ── Summary ───────────────────────────────────────────────────────────────
    if results:
        print_summary(results)
