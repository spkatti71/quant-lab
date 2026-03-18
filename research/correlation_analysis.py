"""Correlation analysis: macro indicators vs. asset forward returns.

Indicators computed monthly (Jan 2015 – Mar 2026):
  PE            — Nifty 50 trailing P/E ratio
  PE_Pct60m     — Rolling 60-month percentile rank of PE (0=cheapest, 100=richest)
  ERP           — Earnings yield (100/PE) minus G-Sec 10Y yield  (% pts)
  GSec_Yield    — India 10-year G-Sec yield (%)
  Real_Yield    — G-Sec yield minus annualised CPI inflation (%)
  CPI_YoY       — India CPI year-on-year inflation (%)
  VIX           — India VIX month-end close
  DY_GSec_Spread— G-Sec yield minus Nifty dividend yield (positive = bonds richer)
  DY_Percentile — Rolling 60-month percentile of dividend yield (high = market cheap)

Assets and forward-return horizons tested:
  ^NSEI           (Nifty 50)
  MOM100.NS       (Momentum proxy — NIFTY200MOM30 unavailable on yfinance)
  ^NSEBANK        (Bank Nifty)
  GOLDBEES.NS     (Gold BeES ETF)
  ^INDIAVIX       (VIX itself as an asset for completeness)
  Horizons: +1 month, +2 months, +3 months

Data sources:
  Prices       — yfinance (auto)
  Nifty PE+DY  — NSE daily archives, falls back to data/raw/nifty_pe.csv
  G-Sec yield  — FRED INDIRLTLT01STM (direct CSV, no key), falls back to 7% constant
  CPI          — FRED INDCPIALLMINMEI (direct CSV, no key), falls back to 6% p.a.
  Combined CSV — data/raw/nifty_pe_gsec.csv accepted if present
                 (columns: Date, Nifty_PE, GSec_Yield)

Output:
  Printed correlation table sorted by |correlation|, weak signals (|r|<0.15) flagged.
  Focused comparison table: DY_GSec_Spread + DY_Percentile vs. ERP.
  Saved to reports/csv/correlation_analysis.csv
"""

from __future__ import annotations

import io
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_RAW_DIR, REPORTS_DIR

warnings.filterwarnings("ignore", category=FutureWarning)

# ── constants ──────────────────────────────────────────────────────────────────
START             = "2015-01-01"
END               = "2026-03-31"
DAILY_START       = "2013-01-01"          # extra history for rolling indicators
PE_PERCENTILE_WIN = 60                    # months for rolling PE percentile
WEAK_SIGNAL_THRESHOLD = 0.15              # |r| below this → flag as weak

FRED_CPI_SERIES   = "INDCPIALLMINMEI"
FRED_GSEC_SERIES  = "INDIRLTLT01STM"
GSEC_FALLBACK     = 7.0                   # % p.a. constant if FRED unreachable
CPI_FALLBACK_PA   = 6.0                   # % p.a. constant if FRED unreachable

COMBINED_PE_GSEC_CSV = DATA_RAW_DIR / "nifty_pe_gsec.csv"
NIFTY_PE_CSV         = DATA_RAW_DIR / "nifty_pe.csv"
GSEC_YIELD_CSV       = DATA_RAW_DIR / "gsec_yield.csv"

ASSET_TICKERS = {
    "NSEI":    "^NSEI",
    "MOM100":  "MOM100.NS",       # Momentum proxy (NIFTY200MOM30 not on yfinance)
    "BANK":    "^NSEBANK",
    "GOLD":    "GOLDBEES.NS",
    "VIX":     "^INDIAVIX",
}

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/",
}


# ══════════════════════════════════════════════════════════════════════════════
# 1 · DATA FETCHING
# ══════════════════════════════════════════════════════════════════════════════

def _to_month_end(s: pd.Series, name: str) -> pd.Series:
    """Normalise any DatetimeIndex series to month-end frequency."""
    s = s.copy().astype(float)
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp("M")
    s = s.sort_index()
    s.name = name
    return s


def fetch_monthly_returns(
    ticker: str,
    label:  str,
    start:  str = DAILY_START,
    end:    str = END,
) -> pd.Series | None:
    """Fetch daily closes from yfinance and resample to monthly returns."""
    try:
        raw = yf.download(ticker, start=start, end=end,
                          auto_adjust=True, progress=False)
        if raw.empty:
            return None
        close   = raw["Close"].squeeze().dropna()
        monthly = close.resample("ME").last()[START:END]
        ret     = monthly.pct_change().dropna()
        ret.name = label
        return ret
    except Exception:
        return None


def _fred_csv(series_id: str) -> pd.Series:
    """Download a FRED public series as CSV without an API key."""
    url  = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    # Column name may be the series ID or 'VALUE'
    date_col  = df.columns[0]
    value_col = df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)
    series = pd.to_numeric(df[value_col], errors="coerce").dropna()
    return series


def fetch_gsec_yield(start: str = DAILY_START, end: str = END) -> pd.Series:
    """Fetch India 10Y G-Sec yield — FRED → CSV fallback → constant."""
    # Try combined CSV first (legacy format)
    if COMBINED_PE_GSEC_CSV.exists():
        try:
            df = pd.read_csv(COMBINED_PE_GSEC_CSV)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
            if "GSec_Yield" in df.columns:
                s = _to_month_end(df["GSec_Yield"], "GSec_Yield")
                print("  ✓ G-Sec yield from combined CSV")
                return s
        except Exception:
            pass

    # Separate CSV fallback
    if GSEC_YIELD_CSV.exists():
        try:
            df = pd.read_csv(GSEC_YIELD_CSV)
            date_col = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
            df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
            df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
            matched = [c for c in df.columns if "yield" in c.lower()]
            val_col = matched[0] if matched else df.columns[0]
            s = _to_month_end(df[val_col], "GSec_Yield")
            print("  ✓ G-Sec yield from gsec_yield.csv")
            return s
        except Exception:
            pass

    # FRED auto-fetch
    try:
        raw = _fred_csv(FRED_GSEC_SERIES)
        raw = raw[(raw.index >= start) & (raw.index <= end)]
        s   = _to_month_end(raw, "GSec_Yield")
        print(f"  ✓ G-Sec yield from FRED ({len(s)} months)")
        return s
    except Exception as e:
        print(f"  ✗ G-Sec FRED failed: {e} — using constant {GSEC_FALLBACK}%")

    idx = pd.date_range(start=START, end=END, freq="ME")
    return pd.Series(GSEC_FALLBACK, index=idx, name="GSec_Yield")


def fetch_nifty_pe_and_dy(start: str = START, end: str = END) -> pd.DataFrame:
    """Fetch Nifty PE and Dividend Yield together — combined CSV → NSE archives.

    Returns:
        DataFrame with columns Nifty_PE and Div_Yield (month-end index).
    """
    # Try combined CSV (if it has Div_Yield too)
    if COMBINED_PE_GSEC_CSV.exists():
        try:
            df = pd.read_csv(COMBINED_PE_GSEC_CSV)
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
            if "Nifty_PE" in df.columns and "Div_Yield" in df.columns:
                pe = _to_month_end(df["Nifty_PE"], "Nifty_PE")
                dy = _to_month_end(df["Div_Yield"], "Div_Yield")
                print("  ✓ Nifty PE + Div Yield from combined CSV")
                return pd.DataFrame({"Nifty_PE": pe, "Div_Yield": dy})
            if "Nifty_PE" in df.columns:
                pe = _to_month_end(df["Nifty_PE"], "Nifty_PE")
                print("  ✓ Nifty PE from combined CSV (no Div_Yield column)")
                return pd.DataFrame({"Nifty_PE": pe})
        except Exception:
            pass

    # Separate PE CSV (no dividend yield here)
    if NIFTY_PE_CSV.exists():
        try:
            df      = pd.read_csv(NIFTY_PE_CSV)
            date_c  = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
            df[date_c] = pd.to_datetime(df[date_c], dayfirst=True, errors="coerce")
            df      = df.dropna(subset=[date_c]).set_index(date_c).sort_index()
            pe_col  = next((c for c in df.columns if "pe" in c.lower()), df.columns[0])
            pe      = _to_month_end(df[pe_col], "Nifty_PE")
            # check for DY column
            dy_col  = next((c for c in df.columns if "div" in c.lower() or "yield" in c.lower()), None)
            result  = {"Nifty_PE": pe}
            if dy_col:
                result["Div_Yield"] = _to_month_end(df[dy_col], "Div_Yield")
                print("  ✓ Nifty PE + Div Yield from nifty_pe.csv")
            else:
                print("  ✓ Nifty PE from nifty_pe.csv (no Div_Yield column)")
            return pd.DataFrame(result)
        except Exception:
            pass

    # NSE daily archives — extract PE and Div Yield together in one pass
    print("Fetching Nifty PE + Div Yield from NSE archives …")
    month_ends = pd.date_range(start=start, end=end, freq="BME")
    records: list[dict] = []
    session = requests.Session()
    session.get("https://www.nseindia.com", headers=_NSE_HEADERS, timeout=15)
    time.sleep(1)

    for i, dt in enumerate(month_ends):
        url = (
            "https://archives.nseindia.com/content/indices/"
            f"ind_close_all_{dt.strftime('%d%m%Y')}.csv"
        )
        try:
            resp   = requests.get(url, headers=_NSE_HEADERS, timeout=15)
            resp.raise_for_status()
            df_day = pd.read_csv(io.StringIO(resp.text))
            idx_c  = df_day.columns[0]
            row    = df_day[df_day[idx_c].astype(str).str.strip().str.upper() == "NIFTY 50"]
            if row.empty:
                continue

            pe_c = next(
                (c for c in df_day.columns if "p/e" in c.lower()
                 or c.strip().upper() == "PE"),
                None,
            )
            dy_c = next(
                (c for c in df_day.columns if "div" in c.lower()
                 and "yield" in c.lower()),
                None,
            )
            rec: dict = {"date": dt}
            if pe_c is not None:
                pe = pd.to_numeric(row[pe_c].values[0], errors="coerce")
                if not pd.isna(pe):
                    rec["pe"] = float(pe)
            if dy_c is not None:
                dy = pd.to_numeric(row[dy_c].values[0], errors="coerce")
                if not pd.isna(dy):
                    rec["dy"] = float(dy)
            if "pe" in rec:
                records.append(rec)
        except Exception:
            pass
        if (i + 1) % 24 == 0:
            print(f"  … {i + 1}/{len(month_ends)} months")
        time.sleep(0.15)

    if len(records) < 6:
        raise RuntimeError("Nifty PE unavailable from all sources.")

    df_raw = pd.DataFrame(records).set_index("date")
    result: dict[str, pd.Series] = {
        "Nifty_PE": _to_month_end(df_raw["pe"], "Nifty_PE"),
    }
    if "dy" in df_raw.columns:
        result["Div_Yield"] = _to_month_end(df_raw["dy"], "Div_Yield")
        print(f"  ✓ Nifty PE + Div Yield from NSE archives ({len(df_raw)} months)")
    else:
        print(f"  ✓ Nifty PE from NSE archives ({len(df_raw)} months, no Div Yield)")
    return pd.DataFrame(result)


# Keep backward-compatible alias
def fetch_nifty_pe(start: str = START, end: str = END) -> pd.Series:
    return fetch_nifty_pe_and_dy(start, end)["Nifty_PE"]


def fetch_cpi(start: str = DAILY_START, end: str = END) -> pd.Series:
    """Fetch India CPI all-items from FRED (no key); fall back to constant."""
    try:
        raw = _fred_csv(FRED_CPI_SERIES)
        raw = raw[(raw.index >= start) & (raw.index <= end)]
        cpi = _to_month_end(raw, "CPI")
        print(f"  ✓ India CPI from FRED ({len(cpi)} months)")
        return cpi
    except Exception as e:
        print(f"  ✗ CPI FRED failed: {e}")

    # Constant fallback: index level anchored at 100, growing at CPI_FALLBACK_PA
    idx   = pd.date_range(start=start, end=end, freq="ME")
    rates = np.full(len(idx), (1 + CPI_FALLBACK_PA / 100) ** (1 / 12))
    level = pd.Series(np.cumprod(rates) * 100, index=idx, name="CPI")
    print(f"  ⚠ CPI using constant {CPI_FALLBACK_PA}% p.a. fallback")
    return level


# ══════════════════════════════════════════════════════════════════════════════
# 2 · BUILD INDICATOR PANEL
# ══════════════════════════════════════════════════════════════════════════════

def compute_indicators(
    pe:        pd.Series,
    gsec:      pd.Series,
    cpi:       pd.Series,
    vix:       pd.Series,
    div_yield: pd.Series | None = None,
) -> pd.DataFrame:
    """Derive all macro indicators on a common month-end index.

    Args:
        pe:        Monthly Nifty PE ratio.
        gsec:      Monthly G-Sec 10Y yield (% p.a.).
        cpi:       Monthly CPI index level.
        vix:       Monthly VIX close.
        div_yield: Monthly Nifty 50 dividend yield (% p.a.).
                   When provided, adds DY_GSec_Spread and DY_Percentile.

    Returns:
        DataFrame with columns: PE, PE_Pct60m, ERP, GSec_Yield,
                                 Real_Yield, CPI_YoY, VIX,
                                 [DY_GSec_Spread, DY_Percentile if div_yield given]
    """
    build: dict[str, pd.Series] = {
        "PE":         pe,
        "GSec_Yield": gsec,
        "CPI":        cpi,
        "VIX":        vix,
    }
    if div_yield is not None:
        build["Div_Yield"] = div_yield

    df = pd.DataFrame(build).sort_index()

    # ── Rolling percentile rank (no lookahead) ─────────────────────────────
    def _pct_rank(series: pd.Series, window: int = PE_PERCENTILE_WIN,
                  name: str = "pct_rank") -> pd.Series:
        ranks = []
        for i in range(len(series)):
            window_data = series.iloc[max(0, i - window + 1): i + 1].dropna()
            val = series.iloc[i]
            if len(window_data) < 3 or pd.isna(val):
                ranks.append(np.nan)
            else:
                ranks.append(float((window_data < val).sum() / len(window_data) * 100))
        return pd.Series(ranks, index=series.index, name=name)

    df["PE_Pct60m"] = _pct_rank(df["PE"], name="PE_Pct60m")

    # Earnings yield = 100 / PE
    earnings_yield = 100.0 / df["PE"].replace(0, np.nan)
    df["ERP"]      = earnings_yield - df["GSec_Yield"]      # % pts

    # CPI YoY inflation (%)
    df["CPI_YoY"] = df["CPI"].pct_change(12) * 100

    # Real yield = G-Sec yield − CPI YoY
    df["Real_Yield"] = df["GSec_Yield"] - df["CPI_YoY"]

    # ── Dividend yield signals ─────────────────────────────────────────────
    output_cols = ["PE", "PE_Pct60m", "ERP", "GSec_Yield", "Real_Yield", "CPI_YoY", "VIX"]

    if div_yield is not None and "Div_Yield" in df.columns:
        # DY_GSec_Spread: positive means bonds outyield equities on income basis
        # High spread (>5%) → bonds winning; low spread (<3%) → equity attractive
        df["DY_GSec_Spread"] = df["GSec_Yield"] - df["Div_Yield"]

        # DY_Percentile: rolling 60m — high % means dividend yield is historically
        # high (market cheap on yield basis); low % means yield is compressed
        df["DY_Percentile"] = _pct_rank(df["Div_Yield"], name="DY_Percentile")

        output_cols += ["DY_GSec_Spread", "DY_Percentile"]

    return df[output_cols].dropna(how="all")


# ══════════════════════════════════════════════════════════════════════════════
# 3 · FORWARD RETURN PANEL
# ══════════════════════════════════════════════════════════════════════════════

def compute_forward_returns(
    returns: dict[str, pd.Series],
    horizons: tuple[int, ...] = (1, 2, 3),
) -> pd.DataFrame:
    """Compute forward compounded returns for each asset and horizon.

    For horizon H, forward return at date t =
        (1 + ret[t+1]) × (1 + ret[t+2]) × … × (1 + ret[t+H]) − 1

    Args:
        returns:  Dict label → monthly return Series.
        horizons: Tuple of forward horizons in months.

    Returns:
        DataFrame with one column per (asset, horizon) pair,
        e.g. "NSEI_fwd1m", "NSEI_fwd2m", "GOLD_fwd3m", …
    """
    cols: dict[str, pd.Series] = {}
    for label, ret in returns.items():
        ret = ret.sort_index()
        log_ret = np.log1p(ret)          # additive in log space → compound exactly
        for h in horizons:
            # rolling_sum of next H log-returns, then expm1 back to simple return
            fwd_log = log_ret[::-1].rolling(h).sum()[::-1].shift(-(h))
            fwd_simple = np.expm1(fwd_log)
            fwd_simple.name = f"{label}_fwd{h}m"
            cols[fwd_simple.name] = fwd_simple
    return pd.DataFrame(cols)


# ══════════════════════════════════════════════════════════════════════════════
# 4 · CORRELATION MATRIX
# ══════════════════════════════════════════════════════════════════════════════

def compute_correlations(
    indicators: pd.DataFrame,
    fwd_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Pearson correlation between each indicator and each forward-return series.

    Returns:
        DataFrame shape (n_indicators, n_fwd_cols),
        values are correlation coefficients in [−1, 1].
    """
    # Align on common dates, drop rows where either side is NaN
    combined = indicators.join(fwd_returns, how="inner")
    ind_cols = indicators.columns.tolist()
    fwd_cols = fwd_returns.columns.tolist()

    corr_matrix = pd.DataFrame(index=ind_cols, columns=fwd_cols, dtype=float)
    for ind in ind_cols:
        for fwd in fwd_cols:
            pair = combined[[ind, fwd]].dropna()
            if len(pair) < 12:
                corr_matrix.loc[ind, fwd] = np.nan
            else:
                corr_matrix.loc[ind, fwd] = pair[ind].corr(pair[fwd])

    return corr_matrix.astype(float)


# ══════════════════════════════════════════════════════════════════════════════
# 5 · PRINT & SAVE
# ══════════════════════════════════════════════════════════════════════════════

def print_correlation_report(corr: pd.DataFrame) -> None:
    """Print correlations sorted by absolute value, flagging weak signals."""
    # Flatten to a long-form table for sorting
    records = []
    for ind in corr.index:
        for fwd in corr.columns:
            r = corr.loc[ind, fwd]
            if pd.isna(r):
                continue
            asset, horizon = fwd.rsplit("_fwd", 1)
            records.append({
                "Indicator": ind,
                "Asset":     asset,
                "Horizon":   horizon,
                "r":         round(r, 4),
                "|r|":       abs(round(r, 4)),
                "Signal":    "⚠ WEAK" if abs(r) < WEAK_SIGNAL_THRESHOLD else "✓",
            })

    long_df = pd.DataFrame(records).sort_values("|r|", ascending=False)

    sep_wide = "─" * 68
    sep_thin = "─" * 68

    print(f"\n{sep_wide}")
    print("  MACRO INDICATOR → ASSET FORWARD RETURN  CORRELATIONS")
    print(f"  Period: {START} – {END}  |  Weak signal threshold: |r| < {WEAK_SIGNAL_THRESHOLD}")
    print(sep_wide)
    print(f"  {'Indicator':<14}  {'Asset':<10}  {'Horizon':<8}  "
          f"{'r':>7}  {'Signal'}")
    print(sep_thin)

    current_block = None
    for _, row in long_df.iterrows():
        block = row["Indicator"]
        if block != current_block:
            if current_block is not None:
                print()
            print(f"  ── {block} ──")
            current_block = block
        flag = "  ⚠ weak" if row["Signal"] == "⚠ WEAK" else ""
        print(
            f"  {row['Indicator']:<14}  {row['Asset']:<10}  "
            f"{row['Horizon']:<8}  {row['r']:>+7.4f}{flag}"
        )

    print(sep_wide)

    # Summary: best indicator per forward-return column
    print("\n  STRONGEST SIGNAL PER (ASSET × HORIZON):")
    print(f"  {'Asset+Horizon':<18}  {'Best Indicator':<14}  {'r':>7}")
    print("  " + "─" * 44)
    for fwd_col in corr.columns:
        col_vals = corr[fwd_col].dropna().abs()
        if col_vals.empty:
            continue
        best_ind = col_vals.idxmax()
        best_r   = corr.loc[best_ind, fwd_col]
        flag     = "  ⚠" if abs(best_r) < WEAK_SIGNAL_THRESHOLD else ""
        print(f"  {fwd_col:<18}  {best_ind:<14}  {best_r:>+7.4f}{flag}")
    print()


def print_dy_comparison(corr: pd.DataFrame) -> None:
    """Print focused table: DY_GSec_Spread + DY_Percentile vs. ERP for each asset×horizon."""
    focus_inds = [i for i in ["DY_GSec_Spread", "DY_Percentile", "ERP"] if i in corr.index]
    if not focus_inds:
        return

    sep = "─" * 74
    print(f"\n{sep}")
    print("  DIVIDEND YIELD SIGNALS vs ERP  (focused comparison)")
    print(f"  DY_GSec_Spread = G-Sec yield − Div Yield  (positive → bonds richer)")
    print(f"  DY_Percentile  = rolling 60m pct rank of Div Yield  (high → cheap)")
    print(sep)
    print(f"  {'Indicator':<16}  {'Asset':<10}  {'1m':>7}  {'2m':>7}  {'3m':>7}  {'Trend'}")
    print(sep)

    assets = ["NSEI", "MOM100", "BANK", "GOLD", "VIX"]
    for ind in focus_inds:
        for asset in assets:
            row_vals = []
            for h in [1, 2, 3]:
                col = f"{asset}_fwd{h}m"
                r   = corr.loc[ind, col] if col in corr.columns else np.nan
                row_vals.append(r)

            if all(pd.isna(v) for v in row_vals):
                continue

            r1, r2, r3 = row_vals
            # Trend: signal strengthens at longer horizons?
            valid = [(h, v) for h, v in zip([1, 2, 3], row_vals) if not pd.isna(v)]
            if len(valid) >= 2:
                xs = [v[0] for v in valid]
                ys = [abs(v[1]) for v in valid]
                trend = "↑ stronger" if ys[-1] > ys[0] else "↓ weaker"
            else:
                trend = "—"

            def _fmt(v):
                if pd.isna(v):
                    return "     —"
                flag = " ⚠" if abs(v) < WEAK_SIGNAL_THRESHOLD else "  "
                return f"{v:>+6.3f}{flag}"

            print(
                f"  {ind:<16}  {asset:<10}  {_fmt(r1)}  {_fmt(r2)}  {_fmt(r3)}"
                f"  {trend}"
            )
        print()
    print(sep)


def save_correlation_csv(corr: pd.DataFrame, output_dir: Path) -> Path:
    """Save the full correlation matrix to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "correlation_analysis.csv"
    corr.round(4).to_csv(out_path)
    print(f"Correlation matrix saved → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# 6 · MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_correlation_analysis() -> pd.DataFrame:
    """Fetch all data, compute indicators, correlations, print and save."""

    print("=" * 56)
    print("  CORRELATION ANALYSIS — MACRO vs ASSET RETURNS")
    print(f"  Period : {START}  →  {END}")
    print("=" * 56)

    # ── 1. Fetch asset prices ──────────────────────────────────────────────
    print("\n[1/4] Fetching asset prices from yfinance …")
    asset_returns: dict[str, pd.Series] = {}
    for label, ticker in ASSET_TICKERS.items():
        ret = fetch_monthly_returns(ticker, label)
        if ret is not None and not ret.empty:
            asset_returns[label] = ret
            print(f"  ✓ {label} ({ticker}) — {len(ret)} months")
        else:
            print(f"  ✗ {label} ({ticker}) — skipped (no data)")

    # ── 2. Fetch macro data ────────────────────────────────────────────────
    print("\n[2/4] Fetching macro data …")
    pe_dy_df = fetch_nifty_pe_and_dy()
    pe        = pe_dy_df["Nifty_PE"]
    div_yield = pe_dy_df["Div_Yield"] if "Div_Yield" in pe_dy_df.columns else None

    if div_yield is not None:
        current_dy = div_yield.dropna().iloc[-1] if not div_yield.dropna().empty else None
        print(f"  ✓ Div Yield fetched — latest: {current_dy:.2f}%" if current_dy else "  ✓ Div Yield fetched")
    else:
        print("  ⚠ Div Yield not available — DY signals will be skipped")

    gsec = fetch_gsec_yield()
    cpi  = fetch_cpi()

    if div_yield is not None and not div_yield.dropna().empty:
        last_gsec = gsec.dropna().iloc[-1]
        last_dy   = div_yield.dropna().iloc[-1]
        print(f"  ℹ DY–GSec spread: {last_gsec:.2f}% − {last_dy:.2f}% = "
              f"{last_gsec - last_dy:+.2f}% (historical avg ~4.5%)")

    # VIX monthly level (not return) — use the raw close series
    if "VIX" in asset_returns:
        vix_raw = yf.download(
            "^INDIAVIX", start=DAILY_START, end=END,
            auto_adjust=True, progress=False,
        )
        vix_close = vix_raw["Close"].squeeze().dropna().resample("ME").last()
        vix_close = vix_close[START:END]
        vix_close.index = vix_close.index.to_period("M").to_timestamp("M")
        vix_monthly = vix_close.rename("VIX")
    else:
        idx = pd.date_range(start=START, end=END, freq="ME")
        vix_monthly = pd.Series(np.nan, index=idx, name="VIX")

    # ── 3. Compute indicators and forward returns ─────────────────────────
    print("\n[3/4] Computing indicators and forward returns …")
    indicators  = compute_indicators(pe, gsec, cpi, vix_monthly, div_yield=div_yield)
    fwd_returns = compute_forward_returns(asset_returns, horizons=(1, 2, 3))

    print(f"  Indicators  : {len(indicators.columns)} columns, "
          f"{indicators.dropna(how='all').shape[0]} months")
    print(f"  Fwd-return  : {len(fwd_returns.columns)} series")

    # ── 4. Correlations ───────────────────────────────────────────────────
    print("\n[4/4] Computing correlations …")
    corr = compute_correlations(indicators, fwd_returns)

    # ── Print and save ─────────────────────────────────────────────────────
    print_correlation_report(corr)
    print_dy_comparison(corr)
    save_correlation_csv(corr, REPORTS_DIR / "csv")

    return corr


if __name__ == "__main__":
    run_correlation_analysis()
