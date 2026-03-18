"""Task 1 — Frequency comparison table for the upgraded model."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from allocation.full_backtest_comparison import (
    build_dataset, run_backtest, compute_frequency_table,
    _cagr, _sharpe, _max_drawdown, _annual_returns,
)

print("Building dataset (may take a minute)...")
data = build_dataset()

print("Running backtests at 3 frequencies...")
freq_df = compute_frequency_table(data)

# Also run monthly for annual returns
results_monthly = run_backtest("upgraded", data, frequency="monthly")
annual_ret = _annual_returns(results_monthly["ret"].dropna())
bm_annual  = _annual_returns(results_monthly["bm_ret"].dropna())

print()
print("  FINAL MODEL — FREQUENCY COMPARISON (with all fixes + gold momentum filter)")
print("  " + "─" * 75)
print(f"  {'Frequency':<14} {'CAGR(%)':>8} {'Real%':>7} {'Sharpe':>8} {'MaxDD%':>8} {'Rebals':>7} {'Costs':>10} {'Final ₹':>13}")
print("  " + "─" * 75)

for freq, row in freq_df.iterrows():
    print(f"  {freq:<14} {row['CAGR (%)']:>8.2f} {row['Real CAGR (%)']:>7.2f} {row['Sharpe']:>8.3f} {row['Max DD (%)']:>8.2f}% {row['Rebalances']:>7} {row['Costs (₹)']:>10} {row['Final Value (₹)']:>13}")

print("  " + "─" * 75)

best_cagr   = freq_df["CAGR (%)"].idxmax()
best_sharpe = freq_df["Sharpe"].idxmax()
min_cost_idx = freq_df.index[-1]  # half-yearly always lowest cost
print(f"  ★ Best CAGR: {best_cagr}   ★ Best Sharpe: {best_sharpe}   ★ Lowest Cost: {min_cost_idx}")
print()

bm_cagr = round(_cagr(results_monthly["bm_ret"].dropna()) * 100, 2)
print(f"  NIFTY B&H baseline: {bm_cagr:.2f}% CAGR")
print()

# Print year-by-year for the PDF
print("YEAR-BY-YEAR RETURNS:")
all_years = sorted(set(list(annual_ret.keys()) + list(bm_annual.keys())))
for yr in all_years:
    m_ret  = annual_ret.get(yr, float("nan")) * 100
    bm_ret = bm_annual.get(yr, float("nan")) * 100
    edge   = m_ret - bm_ret
    print(f"  {yr}: Model={m_ret:.2f}%  Nifty={bm_ret:.2f}%  Edge={edge:+.2f}pp")

# Export results dict for use by PDF generator
import json, os
os.makedirs(ROOT / "reports" / "csv", exist_ok=True)

results_out = {
    "freq_table": freq_df.reset_index().to_dict(orient="records"),
    "annual_model": {str(k): round(v*100, 2) for k, v in annual_ret.items()},
    "annual_nifty": {str(k): round(v*100, 2) for k, v in bm_annual.items()},
    "bm_cagr": bm_cagr,
    "monthly_metrics": {
        "cagr": round(_cagr(results_monthly["ret"].dropna()) * 100, 2),
        "real_cagr": round(_cagr(results_monthly["real_ret"].dropna()) * 100, 2),
        "sharpe": round(_sharpe(results_monthly["ret"].dropna()), 3),
        "max_dd": round(_max_drawdown(results_monthly["ret"].dropna()) * 100, 2),
        "final_value": round(results_monthly["value"].iloc[-1], 0),
    },
}

out_path = ROOT / "reports" / "csv" / "frequency_comparison_results.json"
with open(out_path, "w") as f:
    json.dump(results_out, f, indent=2)

print(f"\nResults saved to: {out_path}")
