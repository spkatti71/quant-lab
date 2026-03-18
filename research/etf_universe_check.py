"""ETF universe data availability check + factor-regime study for India ETFs.

TASK 1 — Data availability check
  - Original universe + corrected retry tickers for failed ones
  - Reports: start date, months of data, CAGR, correlation with ^NSEI
  - Flags any ETF with < 5 years as INSUFFICIENT

TASK 2 — Factor-regime correlation study
  - Uses macro regime labels from reports/csv/full_backtest_monthly.csv
    (REFLATION / GOLDILOCKS from the fully-calibrated upgraded model)
  - For each ETF with sufficient data computes per-regime:
      avg monthly return, annualised return, Sharpe, win-rate vs Nifty
  - Ranks ETFs within each regime and flags best for each
  - Saves to reports/csv/etf_regime_analysis.csv

Run:
    cd quant-lab
    python research/etf_universe_check.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── ETF universe (original) ────────────────────────────────────────────────────
ETFS_ORIGINAL: list[tuple[str, str]] = [
    ("^NSEI",              "Nifty 50 (benchmark)"),
    ("NIFTY200MOM30.NS",   "Momentum factor (Nifty200Mom30)"),
    ("JUNIORBEES.NS",      "Nifty Next-50"),
    ("NIFTYQLFT.NS",       "Quality 30 factor"),
    ("NIFTYALPHA50.NS",    "Alpha 50"),
    ("MIDSMALLCAP400.NS",  "Mid+Small cap 400"),
    ("NIFTYMIDCAP150.NS",  "Mid cap 150"),
    ("MOM100.NS",          "Momentum 100"),
    ("GOLDBEES.NS",        "Gold BeES"),
    ("LIQUIDBEES.NS",      "Liquid BeES"),
    ("NIFTYGILT.NS",       "Gilt (long-duration bond)"),
]

# ── TASK 1: corrected / alternate tickers for those that failed ────────────────
ETFS_RETRY: list[tuple[str, str]] = [
    ("QUAL30IETF.NS",   "Quality 30 (ICICI Nifty200 Quality30 ETF)"),
    ("ALPHA.NS",        "Alpha 50 (Kotak Nifty Alpha50 ETF)"),
    ("LOWVOLIETF.NS",   "Low Volatility 30 (ICICI Nifty100 LowVol30)"),
    ("NIFTYQLITY.NS",   "Quality ETF (ABSL Nifty200 Quality — alt)"),
    ("MIDCAP150.NS",    "Mid cap 150 (alt ticker)"),
]

FETCH_START      = "2005-01-01"
MIN_MONTHS       = 60             # 5 years
BENCHMARK_TICKER = "^NSEI"
RF_MONTHLY       = 0.005          # 6% p.a. / 12 = liquid fund floor

REGIME_CSV = ROOT / "reports" / "csv" / "full_backtest_monthly.csv"
OUT_CSV    = ROOT / "reports" / "csv" / "etf_regime_analysis.csv"


# ══════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _fetch_monthly(ticker: str) -> pd.Series | None:
    """Download daily closes and resample to month-end. Returns None on failure."""
    for attempt in range(1, 4):
        try:
            raw = yf.download(
                ticker, start=FETCH_START,
                auto_adjust=True, progress=False,
            )
            if raw.empty:
                return None
            close = raw["Close"].squeeze().dropna()
            if len(close) < 5:
                return None
            return close.resample("ME").last().dropna()
        except Exception:
            if attempt < 3:
                time.sleep(2 ** attempt)
    return None


def _cagr(monthly_prices: pd.Series) -> float:
    """CAGR (%) from a monthly price series."""
    if len(monthly_prices) < 2:
        return float("nan")
    years = (monthly_prices.index[-1] - monthly_prices.index[0]).days / 365.25
    return float((monthly_prices.iloc[-1] / monthly_prices.iloc[0]) ** (1 / years) - 1) * 100


def _corr(ret_a: pd.Series, ret_b: pd.Series) -> float:
    common = ret_a.index.intersection(ret_b.index)
    if len(common) < 12:
        return float("nan")
    return float(ret_a.loc[common].corr(ret_b.loc[common]))


def _sharpe(monthly_ret: pd.Series, rf: float = RF_MONTHLY) -> float:
    r = monthly_ret.dropna()
    if len(r) < 6:
        return float("nan")
    excess = r - rf
    return float(excess.mean() / excess.std() * np.sqrt(12))


def _annualised(monthly_ret: pd.Series) -> float:
    r = monthly_ret.dropna()
    if len(r) < 1:
        return float("nan")
    return float((1 + r).prod() ** (12 / len(r)) - 1) * 100


# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 — DATA AVAILABILITY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def run_availability_check(
    etf_list: list[tuple[str, str]],
    benchmark_monthly: pd.Series,
    section_title: str,
) -> dict[str, pd.Series]:
    """Fetch each ETF, print availability table, return dict of monthly price series."""
    sep = "═" * 102
    print(f"\n{sep}")
    print(f"  {section_title}")
    print(sep)

    usable: dict[str, pd.Series] = {}
    records: list[dict] = []

    bm_ret = benchmark_monthly.pct_change().dropna()

    for ticker, label in etf_list:
        print(f"  Fetching {ticker:<22}  {label} …", end=" ", flush=True)
        monthly = _fetch_monthly(ticker)

        if monthly is None or len(monthly) < 2:
            print("FAILED")
            records.append({
                "ticker": ticker, "label": label,
                "start_date": pd.NaT, "months": 0,
                "cagr_pct": float("nan"), "corr_nsei": float("nan"),
                "status": "FETCH FAILED",
            })
            time.sleep(0.4)
            continue

        n          = len(monthly)
        start      = monthly.index[0]
        cagr_val   = _cagr(monthly)
        corr_val   = _corr(monthly.pct_change().dropna(), bm_ret)
        sufficient = n >= MIN_MONTHS
        status     = "OK" if sufficient else "INSUFFICIENT — need proxy or skip"

        print(f"{start.strftime('%Y-%m')}  {n:>4} mo  CAGR={cagr_val:>6.1f}%")

        records.append({
            "ticker": ticker, "label": label,
            "start_date": start, "months": n,
            "cagr_pct": cagr_val, "corr_nsei": corr_val,
            "status": status,
        })
        if sufficient:
            usable[ticker] = monthly
        time.sleep(0.4)

    df = pd.DataFrame(records).sort_values(
        "start_date", na_position="last",
        key=lambda s: s.fillna(pd.Timestamp.max),
    ).reset_index(drop=True)

    # Print table
    print(f"\n  {'Ticker':<22}  {'Label':<36}  {'Start':>7}  {'Mo':>4}  "
          f"{'CAGR%':>7}  {'CorrNSEI':>9}  Status")
    print(f"  {'─'*22}  {'─'*36}  {'─'*7}  {'─'*4}  {'─'*7}  {'─'*9}  {'─'*36}")

    for _, row in df.iterrows():
        start_s = row["start_date"].strftime("%Y-%m") if pd.notna(row["start_date"]) else "N/A"
        cagr_s  = f"{row['cagr_pct']:>7.1f}"  if pd.notna(row["cagr_pct"])  else "    N/A"
        corr_s  = f"{row['corr_nsei']:>9.3f}" if pd.notna(row["corr_nsei"]) else "      N/A"
        flag    = "⚠ " if row["status"] != "OK" else "✓ "
        print(f"  {row['ticker']:<22}  {row['label']:<36}  {start_s:>7}  "
              f"{int(row['months']):>4}  {cagr_s}  {corr_s}  {flag}{row['status']}")

    print(sep)

    ok     = df[df["status"] == "OK"]
    insuff = df[~df["status"].isin(["OK", "FETCH FAILED"])]
    failed = df[df["status"] == "FETCH FAILED"]

    print(f"\n  Summary:")
    if not ok.empty:
        print(f"    ✓  Usable (≥5y) : {len(ok):>3}  —  {', '.join(ok['ticker'])}")
    if not insuff.empty:
        print(f"    ⚠  Insufficient  : {len(insuff):>3}  —  {', '.join(insuff['ticker'])}")
    if not failed.empty:
        print(f"    ✗  Fetch failed  : {len(failed):>3}  —  {', '.join(failed['ticker'])}")

    return usable


# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 — FACTOR REGIME CORRELATION STUDY
# ══════════════════════════════════════════════════════════════════════════════

def load_regime_series() -> pd.Series | None:
    """Load macro regime labels from the backtest CSV."""
    if not REGIME_CSV.exists():
        return None
    df = pd.read_csv(REGIME_CSV, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    df.index = df.index.to_period("M").to_timestamp("M")
    return df["macro_regime"]


def run_regime_study(
    all_usable: dict[str, pd.Series],
    regime_series: pd.Series,
) -> pd.DataFrame:
    """Compute per-regime performance stats for each usable ETF.

    Returns a tidy DataFrame one row per (ticker, regime).
    """
    sep = "═" * 102
    print(f"\n{sep}")
    print("  TASK 2 — FACTOR REGIME CORRELATION STUDY")
    print(f"  Regime source : {REGIME_CSV.name}  "
          f"({regime_series.value_counts().to_dict()})")
    print(sep)

    regimes  = sorted(regime_series.dropna().unique())
    bm_ret   = all_usable[BENCHMARK_TICKER].pct_change().dropna() if BENCHMARK_TICKER in all_usable else None

    # ── build return series for every ETF aligned to regime index ─────────
    etf_labels = {
        "^NSEI":             "Nifty 50",
        "JUNIORBEES.NS":     "JuniorBees (Next50)",
        "GOLDBEES.NS":       "Gold BeES",
        "LIQUIDBEES.NS":     "Liquid BeES",
        "MOM100.NS":         "MOM100 (Momentum)",
        "NIFTYMIDCAP150.NS": "MidCap150",
        # retry successes get added dynamically
    }

    records: list[dict] = []

    for ticker, price in all_usable.items():
        ret = price.pct_change().dropna()
        label = etf_labels.get(ticker, ticker)

        row_base: dict = {"ticker": ticker, "label": label}

        for regime in regimes:
            regime_dates = regime_series[regime_series == regime].index
            regime_ret   = ret.loc[ret.index.intersection(regime_dates)]

            if len(regime_ret) < 3:
                row_base[f"{regime}_n"]        = 0
                row_base[f"{regime}_avg_mo"]   = float("nan")
                row_base[f"{regime}_ann"]      = float("nan")
                row_base[f"{regime}_sharpe"]   = float("nan")
                row_base[f"{regime}_win_nsei"] = float("nan")
                continue

            avg_mo  = float(regime_ret.mean() * 100)
            ann     = float((1 + regime_ret).prod() ** (12 / len(regime_ret)) - 1) * 100
            sharpe  = _sharpe(regime_ret)

            # win-rate vs Nifty within this regime
            if bm_ret is not None and ticker != BENCHMARK_TICKER:
                common = regime_ret.index.intersection(
                    bm_ret.loc[bm_ret.index.intersection(regime_dates)].index
                )
                win_rate = float((regime_ret.loc[common] > bm_ret.loc[common]).mean() * 100) \
                           if len(common) > 0 else float("nan")
            else:
                win_rate = float("nan")

            row_base[f"{regime}_n"]        = len(regime_ret)
            row_base[f"{regime}_avg_mo"]   = avg_mo
            row_base[f"{regime}_ann"]      = ann
            row_base[f"{regime}_sharpe"]   = sharpe
            row_base[f"{regime}_win_nsei"] = win_rate

        records.append(row_base)

    result = pd.DataFrame(records)

    # ── derive "best regime" label ─────────────────────────────────────────
    def best_regime(row: pd.Series) -> str:
        vals = {r: row.get(f"{r}_ann", float("nan")) for r in regimes}
        valid = {k: v for k, v in vals.items() if pd.notna(v)}
        if not valid:
            return "—"
        return max(valid, key=valid.__getitem__)

    result["best_regime"] = result.apply(best_regime, axis=1)

    # ── print table ───────────────────────────────────────────────────────
    col_w = 20

    for regime in regimes:
        regime_months = int(regime_series[regime_series == regime].count())
        print(f"\n  ── {regime}  ({regime_months} months) ─────────────────────────────────")
        print(f"  {'ETF':<22}  {'Label':<22}  {'N':>3}  {'AvgMo%':>7}  "
              f"{'Ann%':>7}  {'Sharpe':>7}  {'Win%vsNSEI':>11}")
        print(f"  {'─'*22}  {'─'*22}  {'─'*3}  {'─'*7}  {'─'*7}  {'─'*7}  {'─'*11}")

        sub = result[["ticker", "label",
                       f"{regime}_n", f"{regime}_avg_mo",
                       f"{regime}_ann", f"{regime}_sharpe",
                       f"{regime}_win_nsei"]].copy()
        sub = sub.sort_values(f"{regime}_ann", ascending=False)

        best_ann = sub[f"{regime}_ann"].max()

        for _, row in sub.iterrows():
            n       = int(row[f"{regime}_n"]) if pd.notna(row[f"{regime}_n"]) else 0
            avg_mo  = f"{row[f'{regime}_avg_mo']:>7.2f}" if pd.notna(row[f"{regime}_avg_mo"]) else "    N/A"
            ann     = f"{row[f'{regime}_ann']:>7.2f}"    if pd.notna(row[f"{regime}_ann"])    else "    N/A"
            sharpe  = f"{row[f'{regime}_sharpe']:>7.3f}" if pd.notna(row[f"{regime}_sharpe"]) else "    N/A"
            win     = f"{row[f'{regime}_win_nsei']:>11.1f}" if pd.notna(row[f"{regime}_win_nsei"]) else "        N/A"
            star    = " ★ BEST" if pd.notna(row[f"{regime}_ann"]) and abs(row[f"{regime}_ann"] - best_ann) < 0.001 else ""
            print(f"  {row['ticker']:<22}  {row['label']:<22}  {n:>3}  "
                  f"{avg_mo}  {ann}  {sharpe}  {win}{star}")

    # ── summary: best ETF per regime ──────────────────────────────────────
    print(f"\n  {'─'*102}")
    print(f"  BEST ETF PER REGIME (by annualised return within regime)")
    print(f"  {'─'*102}")
    print(f"  {'ETF':<22}  {'Label':<24}  ", end="")
    for r in regimes:
        print(f"  {r+' Ann%':>16}  {'Sharpe':>7}", end="")
    print("  Best regime")
    print(f"  {'─'*22}  {'─'*24}  ", end="")
    for _ in regimes:
        print(f"  {'─'*16}  {'─'*7}", end="")
    print(f"  {'─'*12}")

    for _, row in result.sort_values(
        f"{regimes[0]}_ann" if regimes else "ticker", ascending=False
    ).iterrows():
        print(f"  {row['ticker']:<22}  {row['label']:<24}  ", end="")
        for r in regimes:
            ann    = f"{row[f'{r}_ann']:>16.2f}" if pd.notna(row[f"{r}_ann"]) else f"{'N/A':>16}"
            sharpe = f"{row[f'{r}_sharpe']:>7.3f}" if pd.notna(row[f"{r}_sharpe"]) else f"{'N/A':>7}"
            print(f"  {ann}  {sharpe}", end="")
        print(f"  {row['best_regime']}")

    print(f"\n  {'─'*102}")
    print(f"  REGIME SELECTION GUIDE  (which ETF to hold in each regime)")
    print(f"  {'─'*102}")
    for regime in regimes:
        col = f"{regime}_ann"
        best_row = result.loc[result[col].idxmax()] if result[col].notna().any() else None
        if best_row is not None:
            print(f"  {regime:<12} → top ETF: {best_row['ticker']:<22} "
                  f"({best_row['label']})  "
                  f"ann={best_row[col]:.2f}%  "
                  f"sharpe={best_row[f'{regime}_sharpe']:.3f}")

    return result


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    master_sep = "═" * 102
    print(f"\n{master_sep}")
    print("  QUANT-LAB · INDIA ETF UNIVERSE CHECK  +  FACTOR REGIME STUDY")
    print(f"  Min history for 'usable': {MIN_MONTHS} months (5 years)")
    print(master_sep)

    # ── fetch benchmark once ───────────────────────────────────────────────
    print(f"\n  Fetching benchmark {BENCHMARK_TICKER} …")
    bm_monthly = _fetch_monthly(BENCHMARK_TICKER)
    if bm_monthly is None:
        print("  ✗ Benchmark fetch failed — aborting.")
        sys.exit(1)
    print(f"  ✓ {BENCHMARK_TICKER}: {len(bm_monthly)} months  "
          f"({bm_monthly.index[0].strftime('%Y-%m')} → {bm_monthly.index[-1].strftime('%Y-%m')})")

    # ── TASK 1a: original universe ─────────────────────────────────────────
    usable_orig = run_availability_check(
        ETFS_ORIGINAL, bm_monthly,
        "TASK 1a — ORIGINAL ETF UNIVERSE",
    )

    # ── TASK 1b: retry with corrected tickers ─────────────────────────────
    usable_retry = run_availability_check(
        ETFS_RETRY, bm_monthly,
        "TASK 1b — RETRY: CORRECTED NSE TICKERS",
    )

    # Merge all usable ETFs (retry wins over original if same ticker)
    all_usable: dict[str, pd.Series] = {
        BENCHMARK_TICKER: bm_monthly,
        **usable_orig,
        **usable_retry,
    }
    all_usable.pop(BENCHMARK_TICKER, None)   # avoid duplicate; re-add once
    all_usable = {BENCHMARK_TICKER: bm_monthly, **all_usable}

    # ── TASK 2: regime study ───────────────────────────────────────────────
    print(f"\n  Loading regime labels from {REGIME_CSV.name} …")
    regime_series = load_regime_series()

    if regime_series is None:
        print(f"  ✗ {REGIME_CSV} not found — run full_backtest_comparison.py first.")
        print("  Skipping Task 2.")
        return

    print(f"  ✓ {len(regime_series)} regime months loaded  "
          f"({regime_series.value_counts().to_dict()})")

    regime_result = run_regime_study(all_usable, regime_series)

    # ── save regime CSV ───────────────────────────────────────────────────
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    regime_result.to_csv(OUT_CSV, index=False)
    print(f"\n  Regime analysis saved → {OUT_CSV}  ({len(regime_result)} ETFs)")
    print(f"\n{master_sep}\n  Done.\n{master_sep}\n")


if __name__ == "__main__":
    main()
