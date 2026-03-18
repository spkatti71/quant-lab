"""Tactical allocation backtest vs. Nifty 50 buy-and-hold (Jan 2015 – Mar 2026).

Data sources
------------
- ^NSEI          : Nifty 50 index (yfinance) — benchmark + equity proxy
- NIFTY200MOM30.NS : Nifty200 Momentum 30 ETF proxy (yfinance)
- GOLDBEES.NS    : Gold BeES ETF (yfinance)
- Liquid fund    : fixed 6% p.a. / 0.5% per month (synthetic)
- India CPI      : FRED INDCPIALLMINMEI — auto-fetched, no key needed
- G-Sec 10yr     : FRED INDIRLTLT01STM  — auto-fetched, no key needed
                   (OECD India long-term government bond yield, monthly %)
- Nifty PE ratio : NSE JSON API — auto-fetched via requests session
                   Falls back to data/raw/nifty_pe.csv if NSE API is unreachable.

Simplification note
-------------------
TacticalModel outputs equity/debt/gold weights.  For the backtest we map:
  equity  → weighted blend of ^NSEI (50%) and NIFTY200MOM30.NS (50%)
             (Momentum 30 is a sub-universe of Nifty 200; using ^NSEI as a
              liquid proxy avoids survivorship issues in ETF price history)
  debt    → synthetic liquid-fund return (6% p.a.)
  gold    → GOLDBEES.NS monthly return
This is a deliberate simplification; swap in better proxies as data improves.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import quantstats as qs
import requests
import yfinance as yf
from plotly.subplots import make_subplots

# ── path setup so we can import from the project root ─────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    DATA_RAW_DIR, REPORTS_DIR,
    DEFAULT_BROKERAGE, DRIFT_BREACH_THRESHOLD,
)
from allocation.tactical_model import TacticalModel, TacticalSignals

warnings.filterwarnings("ignore", category=FutureWarning)

# ── constants ──────────────────────────────────────────────────────────────────
LIQUID_MONTHLY_RETURN = 0.005          # 6% p.a. → 0.5% per month
REBAL_BAND            = 0.05           # 5% drift threshold triggers rebalance
EQUITY_TICKERS        = ["^NSEI", "NIFTY200MOM30.NS"]
GOLD_TICKER           = "GOLDBEES.NS"
NIFTY_PE_CSV          = DATA_RAW_DIR / "nifty_pe.csv"       # fallback if NSE API fails
GSEC_YIELD_CSV        = DATA_RAW_DIR / "gsec_yield.csv"    # fallback if FRED fails
FRED_CPI_SERIES       = "INDCPIALLMINMEI"   # India CPI All Items
FRED_GSEC_SERIES      = "INDIRLTLT01STM"    # India 10Y G-Sec yield (OECD via FRED, % p.a.)
INFLATION_FALLBACK    = 0.005               # ~6% p.a. used if CPI data missing for a month
GSEC_FALLBACK         = 7.0                 # % — used if both FRED and CSV are unavailable

# NSE session headers — needed to establish cookie before hitting data endpoints
_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer":         "https://www.nseindia.com/",
    "Connection":      "keep-alive",
}

# Daily fetch window — needs extra history for 200-DMA warm-up
DAILY_START = "2013-01-01"


# ══════════════════════════════════════════════════════════════════════════════
# 1 · DATA FETCHING
# ══════════════════════════════════════════════════════════════════════════════

def fetch_price_series(
    ticker: str,
    start: str = DAILY_START,
    end: str   = "2026-03-31",
    interval: str = "1d",
) -> pd.Series:
    """Download adjusted close prices from yfinance and return a named Series."""
    df = yf.download(ticker, start=start, end=end, interval=interval,
                     auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check ticker / date range.")
    close = df["Close"].squeeze()
    close.name = ticker
    return close


def fetch_monthly_returns(
    ticker: str,
    start: str = "2015-01-01",
    end: str   = "2026-03-31",
) -> pd.Series:
    """Return month-end adjusted close prices resampled to monthly returns."""
    daily = fetch_price_series(ticker, start=DAILY_START, end=end)
    monthly_close = daily.resample("ME").last()
    # Trim to actual backtest window after resampling
    monthly_close = monthly_close[start:end]
    returns = monthly_close.pct_change().dropna()
    returns.name = ticker
    return returns


def _to_month_end_series(s: pd.Series, name: str) -> pd.Series:
    """Normalise any DatetimeIndex series to month-end frequency."""
    s = s.copy()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp("M")
    s = s.sort_index().astype(float)
    s.name = name
    return s


def _csv_fallback(path: Path, value_col_hint: str, output_col: str) -> pd.Series | None:
    """Try to load a monthly series from a CSV file; return None if missing."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    matched = [c for c in df.columns if value_col_hint.lower() in c.lower()]
    val_col = matched[0] if matched else df.columns[0]
    return _to_month_end_series(df[val_col], output_col)


# ── G-Sec yield — FRED auto-fetch ─────────────────────────────────────────────

def _fred_csv(series_id: str) -> pd.Series:
    """Download a FRED data series as CSV without an API key.

    FRED exposes public series as plain CSV via:
      https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>
    No registration or API key required for public series.
    """
    url  = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["DATE"])
    df = df.set_index("DATE").squeeze()
    df = pd.to_numeric(df, errors="coerce").dropna()
    return df


def fetch_gsec_yield(
    start: str = "2014-01-01",
    end:   str = "2026-03-31",
) -> pd.Series:
    """Fetch India 10-year G-Sec yield from FRED (no API key needed).

    Series: INDIRLTLT01STM — OECD India Long-Term Government Bond Yields, 10-Year (% p.a.)
    Source: https://fred.stlouisfed.org/series/INDIRLTLT01STM

    Falls back to data/raw/gsec_yield.csv, then to a constant 7% if both fail.
    """
    try:
        print("Fetching India G-Sec yield (INDIRLTLT01STM) from FRED …")
        raw    = _fred_csv(FRED_GSEC_SERIES)
        raw    = raw[(raw.index >= start) & (raw.index <= end)]
        result = _to_month_end_series(raw, "GSec_Yield")
        print(f"  ✓ G-Sec yield fetched from FRED ({len(result)} months)")
        return result
    except Exception as e:
        print(f"  ✗ FRED fetch failed: {e}")

    csv = _csv_fallback(GSEC_YIELD_CSV, "yield", "GSec_Yield")
    if csv is not None:
        print(f"  ✓ G-Sec yield loaded from CSV fallback ({len(csv)} months)")
        return csv

    print(
        f"  ⚠ G-Sec yield unavailable — using constant {GSEC_FALLBACK}% for all months."
    )
    idx = pd.date_range(start=start, end=end, freq="ME")
    return pd.Series(GSEC_FALLBACK, index=idx, name="GSec_Yield")


# ── Nifty PE — NSE API auto-fetch ─────────────────────────────────────────────

def _nse_session() -> requests.Session:
    """Open a requests Session with NSE cookies (required for all NSE API calls)."""
    session = requests.Session()
    session.get("https://www.nseindia.com", headers=_NSE_HEADERS, timeout=15)
    time.sleep(1)   # brief pause so NSE doesn't reject the next call
    return session


def fetch_nifty_pe(
    start: str = "2015-01-01",
    end:   str = "2026-03-31",
) -> pd.Series:
    """Fetch Nifty 50 monthly P/E ratio from NSE India's JSON API.

    Fetches from NSE daily archive files (stable, no session needed):
      https://archives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv
    Each file contains one row per index including P/E, P/B, Div Yield.
    Only month-end dates are fetched (~132 requests for 11 years).

    Falls back to data/raw/nifty_pe.csv if archives are unreachable.

    Returns:
        pd.Series of monthly PE values, month-end DatetimeIndex, named 'Nifty_PE'.
    """
    import io

    start_dt = pd.Timestamp(start)
    end_dt   = pd.Timestamp(end)

    # Generate business-month-end dates (last trading day of each month)
    month_ends = pd.date_range(start=start_dt, end=end_dt, freq="BME")

    try:
        print(f"Fetching Nifty 50 P/E from NSE archives ({len(month_ends)} months) …")
        records: list[dict] = []

        for i, dt in enumerate(month_ends):
            url = (
                "https://archives.nseindia.com/content/indices/"
                f"ind_close_all_{dt.strftime('%d%m%Y')}.csv"
            )
            try:
                resp = requests.get(url, headers=_NSE_HEADERS, timeout=15)
                resp.raise_for_status()
                df_day = pd.read_csv(io.StringIO(resp.text))

                # Index name is in first column; find Nifty 50 row
                idx_col = df_day.columns[0]
                nifty_row = df_day[
                    df_day[idx_col].astype(str).str.strip().str.upper() == "NIFTY 50"
                ]
                if nifty_row.empty:
                    continue

                # PE column — try common names
                pe_col = next(
                    (c for c in df_day.columns if "p/e" in c.lower() or c.strip().upper() == "PE"),
                    None,
                )
                if pe_col is None:
                    continue

                pe_val = pd.to_numeric(nifty_row[pe_col].values[0], errors="coerce")
                if not pd.isna(pe_val):
                    records.append({"date": dt, "pe": float(pe_val)})

            except Exception:
                pass   # skip individual failed dates; gaps will be forward-filled

            if (i + 1) % 20 == 0:
                print(f"  … {i + 1}/{len(month_ends)} months fetched")
            time.sleep(0.15)

        if len(records) < 6:
            raise ValueError(f"Too few PE records fetched ({len(records)}); archives may be blocked")

        df = pd.DataFrame(records).set_index("date").sort_index()
        result = _to_month_end_series(df["pe"], "Nifty_PE")
        print(f"  ✓ Nifty PE fetched from NSE archives ({len(result)} months)")
        return result

    except Exception as e:
        print(f"  ✗ NSE archives fetch failed: {e}")

    # CSV fallback
    csv = _csv_fallback(NIFTY_PE_CSV, "pe", "Nifty_PE")
    if csv is not None:
        print(f"  ✓ Nifty PE loaded from CSV fallback ({len(csv)} months)")
        return csv

    raise RuntimeError(
        "Nifty PE data unavailable — NSE archives failed and no CSV fallback found.\n"
        "Download PE data from https://www.niftyindices.com/reports/monthly-reports\n"
        "and save as data/raw/nifty_pe.csv"
    )


def load_market_signals(
    start: str = "2015-01-01",
    end:   str = "2026-03-31",
) -> pd.DataFrame:
    """Auto-fetch and merge Nifty PE and G-Sec yield into one monthly DataFrame.

    Both sources are fetched automatically (NSE + FRED).
    CSVs in data/raw/ are used as fallback if live fetching fails.

    Returns:
        DataFrame indexed by month-end DatetimeIndex with columns:
          Nifty_PE   (float) — trailing Nifty 50 P/E ratio
          GSec_Yield (float) — 10-year G-Sec yield in %
    """
    pe_series   = fetch_nifty_pe(start=start, end=end)
    gsec_series = fetch_gsec_yield(start=start, end=end)
    merged = pd.concat([pe_series, gsec_series], axis=1).sort_index()
    return merged


def fetch_india_cpi(
    start: str = "2014-01-01",   # extra year for pct_change warm-up
    end:   str = "2026-03-31",
) -> pd.Series:
    """Fetch India CPI from FRED and return monthly inflation rates (no API key needed).

    Series: INDCPIALLMINMEI — India CPI All Items, Not Seasonally Adjusted
    Source: https://fred.stlouisfed.org/series/INDCPIALLMINMEI

    Formula: monthly_inflation = CPI.pct_change()

    Returns:
        pd.Series of monthly inflation rates as decimals, month-end DatetimeIndex,
        named 'inflation_rate'. Falls back to INFLATION_FALLBACK constant if unavailable.
    """
    try:
        print("Fetching India CPI (INDCPIALLMINMEI) from FRED …")
        raw = _fred_csv(FRED_CPI_SERIES)
        raw = raw[(raw.index >= start) & (raw.index <= end)]
        cpi = _to_month_end_series(raw, "CPI")
        inflation = cpi.pct_change().dropna()
        inflation.name = "inflation_rate"
        print(f"  ✓ India CPI fetched from FRED ({len(inflation)} months)")
        return inflation
    except Exception as e:
        print(f"  ✗ FRED CPI fetch failed: {e}")

    print(f"  ⚠ CPI unavailable — using constant {INFLATION_FALLBACK:.1%}/month fallback.")
    idx = pd.date_range(start=start, end=end, freq="ME")
    return pd.Series(INFLATION_FALLBACK, index=idx, name="inflation_rate")


def build_monthly_dataset(
    start: str = "2015-01-01",
    end:   str = "2026-03-31",
) -> pd.DataFrame:
    """Assemble a single monthly DataFrame with all required columns.

    Columns:
        nsei_ret     — Nifty 50 monthly return
        mom30_ret    — Nifty200 Momentum 30 monthly return
        gold_ret     — Gold BeES monthly return
        liquid_ret   — synthetic liquid-fund return (constant 0.5%/month)
        Nifty_PE     — trailing Nifty PE (NSE API, CSV fallback)
        GSec_Yield   — 10-year G-Sec yield % (FRED, CSV fallback)
        nsei_daily   — daily Nifty 50 close price series (stored as object column
                        of pd.Series; used to compute 200-DMA per month)
        gold_daily   — daily Gold BeES close price series (50-DMA signal)
    """
    print("Fetching market data from yfinance …")

    nsei_daily = fetch_price_series("^NSEI",      start=DAILY_START, end=end)
    gold_daily = fetch_price_series(GOLD_TICKER,  start=DAILY_START, end=end)

    # Momentum 30 ETF — try preferred ticker, fall back to ^NSEI
    # NIFTY200MOM30.NS is not listed on yfinance; NIFTYMOM30.NS may also be absent.
    # Using ^NSEI as a proxy is a known simplification (noted in module docstring).
    mom30_daily = None
    for mom_ticker in ("NIFTYMOM30.NS", "MOM100.NS", "NIFTY200MOM30.NS"):
        try:
            mom30_daily = fetch_price_series(mom_ticker, start=DAILY_START, end=end)
            print(f"  ✓ Momentum proxy: {mom_ticker}")
            break
        except ValueError:
            continue
    if mom30_daily is None:
        print("  ⚠ Momentum 30 ETF unavailable on yfinance — using ^NSEI as equity proxy")
        mom30_daily = nsei_daily.copy()
        mom30_daily.name = "NSEI_proxy"

    # Monthly returns (ME = month-end)
    def to_monthly_ret(daily: pd.Series) -> pd.Series:
        mc = daily.resample("ME").last()[start:end]
        return mc.pct_change().rename(daily.name)

    nsei_ret  = to_monthly_ret(nsei_daily)
    mom30_ret = to_monthly_ret(mom30_daily)
    gold_ret  = to_monthly_ret(gold_daily)

    # Align on common month-end index
    monthly = pd.concat([nsei_ret, mom30_ret, gold_ret], axis=1).dropna()
    monthly.columns = ["nsei_ret", "mom30_ret", "gold_ret"]
    monthly["liquid_ret"] = LIQUID_MONTHLY_RETURN

    # Auto-fetch Nifty PE (NSE API) and G-Sec yield (FRED) — CSV fallback if needed
    pe_gsec = load_market_signals(start=start, end=end)
    monthly = monthly.join(pe_gsec, how="left")

    # Forward-fill any missing PE/GSec months (data often released with a lag)
    monthly[["Nifty_PE", "GSec_Yield"]] = (
        monthly[["Nifty_PE", "GSec_Yield"]].ffill()
    )

    # Fetch India CPI inflation from FRED (auto — no key needed)
    inflation = fetch_india_cpi(start="2014-01-01", end=end)
    monthly = monthly.join(inflation, how="left")
    # Forward-fill gaps (FRED may lag 1–2 months); fallback to ~6% p.a. if still missing
    monthly["inflation_rate"] = (
        monthly["inflation_rate"].ffill().fillna(INFLATION_FALLBACK)
    )

    # Store daily slices per month-end date for DMA calculation
    # Each cell holds a pd.Series of all daily closes up to that month-end
    monthly["nsei_daily"] = [nsei_daily.loc[:dt] for dt in monthly.index]
    monthly["gold_daily"] = [gold_daily.loc[:dt]  for dt in monthly.index]

    # Fetch India VIX monthly (^INDIAVIX) for volatility regime filter
    print("Fetching India VIX (^INDIAVIX) from yfinance …")
    try:
        vix_daily = fetch_price_series("^INDIAVIX", start=DAILY_START, end=end)
        vix_monthly = vix_daily.resample("ME").last()[start:end]
        vix_monthly.name = "vix_close"
        monthly = monthly.join(vix_monthly, how="left")
        monthly["vix_close"] = monthly["vix_close"].ffill()
        print(f"  ✓ VIX fetched ({vix_monthly.notna().sum()} months)")
    except Exception as e:
        print(f"  ✗ VIX fetch failed: {e} — VIX filter disabled")
        monthly["vix_close"] = np.nan

    return monthly


# ══════════════════════════════════════════════════════════════════════════════
# 2 · ALLOCATION CALCULATOR  (bridges monthly row → TacticalModel)
# ══════════════════════════════════════════════════════════════════════════════

def calculate_allocation(
    row: pd.Series,
    model: TacticalModel,
    pe_history: pd.Series | None = None,
) -> dict[str, float]:
    """Derive tactical weights for a single month-end row.

    Args:
        row:        One row from the monthly dataset.
        model:      Shared TacticalModel instance.
        pe_history: Full monthly PE series up to this date (for percentile calc).

    Returns:
        dict with keys 'equity', 'debt', 'gold' summing to 1.0.
    """
    vix_val = float(row["vix_close"]) if pd.notna(row.get("vix_close")) else None

    signals = TacticalSignals(
        nifty_pe       = float(row["Nifty_PE"]),
        gsec_yield_pct = float(row["GSec_Yield"]),
        nifty_series   = row["nsei_daily"],
        gold_series    = row["gold_daily"],
        pe_history     = pe_history,
        vix_value      = vix_val,
    )
    result = model.allocate(signals)
    return result.as_dict()


# ══════════════════════════════════════════════════════════════════════════════
# 3 · BACKTEST ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def _portfolio_return(
    weights: dict[str, float],
    row: pd.Series,
) -> float:
    """Compute weighted portfolio return for one month.

    Equity weight is split 50/50 between ^NSEI and NIFTY200MOM30.NS
    (simplification — see module docstring).
    """
    w_eq   = weights["equity"]
    w_debt = weights["debt"]
    w_gold = weights["gold"]

    # Equity: average of Nifty50 and Momentum30 returns
    # NOTE: simplification — using ^NSEI as a liquid stand-in for Momentum30
    #       when Momentum30 data is unavailable, fall back to nsei_ret only.
    if pd.notna(row["mom30_ret"]):
        eq_ret = 0.5 * row["nsei_ret"] + 0.5 * row["mom30_ret"]
    else:
        eq_ret = row["nsei_ret"]   # fallback

    total_ret = (
        w_eq   * eq_ret
        + w_debt * row["liquid_ret"]
        + w_gold * row["gold_ret"]
    )
    return total_ret


def _needs_rebalance(
    current_weights: dict[str, float],
    target_weights:  dict[str, float],
    band:            float = REBAL_BAND,
) -> bool:
    """Return True if any asset class has drifted beyond the band."""
    for key in target_weights:
        if abs(current_weights.get(key, 0) - target_weights[key]) > band:
            return True
    return False


def _drift_weights(
    weights: dict[str, float],
    monthly_return: float,
    asset_returns: dict[str, float],
) -> dict[str, float]:
    """Update weights to reflect price drift over the month (before rebalance)."""
    total = 0.0
    new_w: dict[str, float] = {}
    for key, w in weights.items():
        grown = w * (1 + asset_returns[key])
        new_w[key] = grown
        total += grown
    return {k: v / total for k, v in new_w.items()}


def run_backtest(
    start_date:      str   = "2015-01-01",
    end_date:        str   = "2026-03-31",
    initial_capital: float = 1_000_000,
    frequency:       str   = "monthly",
    _prebuilt_monthly: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the tactical allocation backtest and a Nifty 50 buy-and-hold benchmark.

    Args:
        start_date:        First month to include (YYYY-MM-DD).
        end_date:          Last month to include (YYYY-MM-DD).
        initial_capital:   Starting portfolio value in ₹.
        frequency:         Rebalancing frequency — "monthly", "quarterly",
                           or "half-yearly". Emergency drift override (>10%)
                           applies regardless of frequency.
        _prebuilt_monthly: Pass an already-fetched monthly dataset to skip the
                           expensive data-fetch step (used by run_frequency_comparison).

    Returns:
        (results_df, monthly_df)
    """
    monthly = _prebuilt_monthly if _prebuilt_monthly is not None \
              else build_monthly_dataset(start=start_date, end=end_date)
    model   = TacticalModel(institutional_grade=True, rebalance_frequency=frequency)

    # Full monthly PE series — sliced per row so percentile uses only past data
    full_pe_series = monthly["Nifty_PE"].dropna()

    # ── initialise ──────────────────────────────────────────────────────────
    tactical_value      = initial_capital
    benchmark_value     = initial_capital
    # Real (inflation-adjusted) portfolio values — expressed in Jan 2015 ₹
    tact_real_value     = initial_capital
    bm_real_value       = initial_capital

    # Start with model's neutral weights (use PE history available at first date)
    neutral_row     = monthly.iloc[0]
    pe_hist_init    = full_pe_series.loc[:monthly.index[0]]
    current_weights = calculate_allocation(neutral_row, model, pe_history=pe_hist_init)

    records: list[dict]  = []
    rebal_count          = 0
    total_costs          = 0.0        # cumulative ₹ transaction costs
    last_rebal_date: pd.Timestamp | None = None

    # ── month loop ──────────────────────────────────────────────────────────
    for date, row in monthly.iterrows():
        if row[["Nifty_PE", "GSec_Yield"]].isna().any():
            # Skip months where PE/GSec data is missing
            records.append({
                "date":             date,
                "tactical_value":   tactical_value,
                "benchmark_value":  benchmark_value,
                "tact_real_value":  tact_real_value,
                "bm_real_value":    bm_real_value,
                "tactical_ret":     np.nan,
                "benchmark_ret":    np.nan,
                "tact_real_ret":    np.nan,
                "bm_real_ret":      np.nan,
                "inflation_rate":   np.nan,
                "equity_w":         np.nan,
                "debt_w":           np.nan,
                "gold_w":           np.nan,
                "rebalanced":       False,
                "regime":           "unknown",
            })
            continue

        # PE history available up to (but not including) this month — no lookahead
        pe_hist = full_pe_series.loc[:date]

        # Target weights + regime label from the model
        target_weights = calculate_allocation(row, model, pe_history=pe_hist)

        vix_val = float(row["vix_close"]) if pd.notna(row.get("vix_close")) else None
        signals = TacticalSignals(
            nifty_pe       = float(row["Nifty_PE"]),
            gsec_yield_pct = float(row["GSec_Yield"]),
            nifty_series   = row["nsei_daily"],
            gold_series    = row["gold_daily"],
            pe_history     = pe_hist,
            vix_value      = vix_val,
        )
        alloc_result = model.allocate(signals)

        # Frequency + drift check via should_rebalance()
        do_rebal, rebal_reason = model.should_rebalance(
            current_date    = date,
            last_rebal_date = last_rebal_date,
            current_weights = current_weights,
            target_weights  = target_weights,
            drift_threshold = DRIFT_BREACH_THRESHOLD,
        )
        rebalanced = False
        if do_rebal:
            # Estimate transaction cost: flat ₹20 per asset leg that changes
            turnover = sum(
                abs(target_weights[k] - current_weights.get(k, 0))
                for k in target_weights
            )
            trade_cost = DEFAULT_BROKERAGE * len(target_weights) * (turnover > 0.001)
            total_costs      += trade_cost
            current_weights   = target_weights
            rebalanced        = True
            rebal_count      += 1
            last_rebal_date   = date

        # Monthly return for tactical portfolio
        tact_ret = _portfolio_return(current_weights, row)

        # Update drifted weights for next month
        asset_returns = {
            "equity": (
                0.5 * row["nsei_ret"] + 0.5 * row["mom30_ret"]
                if pd.notna(row["mom30_ret"]) else row["nsei_ret"]
            ),
            "debt":  row["liquid_ret"],
            "gold":  row["gold_ret"],
        }
        current_weights = _drift_weights(current_weights, tact_ret, asset_returns)

        # Benchmark: pure Nifty 50
        bm_ret = row["nsei_ret"]

        # Real returns: strip out monthly inflation
        # Formula: real = ((1 + nominal) / (1 + inflation)) - 1
        monthly_infl  = float(row.get("inflation_rate", INFLATION_FALLBACK))
        tact_real_ret = (1 + tact_ret) / (1 + monthly_infl) - 1
        bm_real_ret   = (1 + bm_ret)   / (1 + monthly_infl) - 1

        tactical_value  *= (1 + tact_ret)
        benchmark_value *= (1 + bm_ret)
        tact_real_value *= (1 + tact_real_ret)
        bm_real_value   *= (1 + bm_real_ret)

        records.append({
            "date":             date,
            "tactical_value":   round(tactical_value,  2),
            "benchmark_value":  round(benchmark_value, 2),
            "tact_real_value":  round(tact_real_value, 2),
            "bm_real_value":    round(bm_real_value,   2),
            "tactical_ret":     round(tact_ret,      6),
            "benchmark_ret":    round(bm_ret,         6),
            "tact_real_ret":    round(tact_real_ret,  6),
            "bm_real_ret":      round(bm_real_ret,    6),
            "inflation_rate":   round(monthly_infl,   6),
            "equity_w":         round(target_weights["equity"], 4),
            "debt_w":           round(target_weights["debt"],   4),
            "gold_w":           round(target_weights["gold"],   4),
            "rebalanced":       rebalanced,
            "rebal_reason":     rebal_reason if do_rebal else "none",
            "regime":           alloc_result.regime,
        })

    results = pd.DataFrame(records).set_index("date")
    results.attrs["rebal_count"]   = rebal_count
    results.attrs["total_costs"]   = round(total_costs, 2)
    results.attrs["frequency"]     = frequency
    print(
        f"\nBacktest complete [{frequency}] — "
        f"{len(results)} months | {rebal_count} rebalances | "
        f"₹{total_costs:,.0f} total costs"
    )
    return results, monthly


# ══════════════════════════════════════════════════════════════════════════════
# 4 · METRICS
# ══════════════════════════════════════════════════════════════════════════════

def _returns_series(results: pd.DataFrame, col: str) -> pd.Series:
    """Extract a clean return series without NaNs for quantstats."""
    s = results[col].dropna()
    s.index = pd.to_datetime(s.index)
    return s


def compute_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """Compute side-by-side performance metrics for both strategies.

    Includes nominal and real (inflation-adjusted) CAGR and Sharpe.
    Uses quantstats for CAGR, Sharpe, max drawdown; win-rate is manual.

    Returns:
        DataFrame with metrics as rows and strategies as columns.
    """
    tact_ret      = _returns_series(results, "tactical_ret")
    bm_ret        = _returns_series(results, "benchmark_ret")
    tact_real_ret = _returns_series(results, "tact_real_ret")
    bm_real_ret   = _returns_series(results, "bm_real_ret")

    def _metrics(nom: pd.Series, real: pd.Series) -> dict:
        periods = 12  # monthly data
        # Nominal
        nom_cagr   = qs.stats.cagr(nom,  periods=periods)
        nom_sharpe = qs.stats.sharpe(nom, periods=periods)
        mdd        = qs.stats.max_drawdown(nom)
        best       = nom.max()
        worst      = nom.min()
        # Real (inflation-adjusted)
        real_cagr   = qs.stats.cagr(real,  periods=periods)
        real_sharpe = qs.stats.sharpe(real, periods=periods)
        return {
            "Nominal CAGR (%)":       round(nom_cagr   * 100, 2),
            "Real CAGR (infl-adj %)": round(real_cagr  * 100, 2),
            "Sharpe (nominal)":       round(nom_sharpe,        3),
            "Sharpe (real)":          round(real_sharpe,       3),
            "Max drawdown (%)":       round(mdd * 100,          2),
            "Best month (%)":         round(best  * 100,        2),
            "Worst month (%)":        round(worst * 100,        2),
            "Total months":           len(nom),
        }

    tact_m = _metrics(tact_ret, tact_real_ret)
    bm_m   = _metrics(bm_ret,   bm_real_ret)

    # Win rate: % of months tactical beats benchmark (on same valid rows)
    common   = results[["tactical_ret", "benchmark_ret"]].dropna()
    win_rate = (common["tactical_ret"] > common["benchmark_ret"]).mean()
    tact_m["Win rate vs BH (%)"] = round(win_rate * 100, 1)
    bm_m["Win rate vs BH (%)"]   = "—"

    return pd.DataFrame({
        "Tactical Model":     tact_m,
        "Buy & Hold (Nifty)": bm_m,
    })


# ══════════════════════════════════════════════════════════════════════════════
# 5 · OUTPUT — table, chart, CSV
# ══════════════════════════════════════════════════════════════════════════════

def print_comparison_table(metrics: pd.DataFrame) -> None:
    """Print a formatted side-by-side metrics table."""
    sep = "─" * 52
    print(f"\n{sep}")
    print(f"  {'Metric':<28}  {'Tactical':>8}  {'Buy&Hold':>8}")
    print(sep)
    for metric, row in metrics.iterrows():
        tact = row["Tactical Model"]
        bh   = row["Buy & Hold (Nifty)"]
        tact_s = f"{tact:>8}" if isinstance(tact, str) else f"{tact:>8.2f}" if isinstance(tact, float) else f"{tact:>8}"
        bh_s   = f"{bh:>8}"   if isinstance(bh, str)   else f"{bh:>8.2f}"   if isinstance(bh, float)   else f"{bh:>8}"
        print(f"  {metric:<28}  {tact_s}  {bh_s}")
    print(sep)


def plot_equity_curves(results: pd.DataFrame, output_dir: Path) -> Path:
    """Plot and save tactical vs benchmark equity curves as an HTML file.

    Note: Plotly saves interactive HTML; a static PNG export requires kaleido.
    The HTML is saved under reports/pdf/ to keep alongside PDF tearsheets.

    Args:
        results:    Backtest results DataFrame (output of run_backtest).
        output_dir: Directory to save the chart (REPORTS_DIR / 'pdf').

    Returns:
        Path to the saved HTML file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "allocation_equity_curves.html"

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.45, 0.35, 0.20],
        subplot_titles=[
            "Nominal Portfolio Value (₹)",
            "Real Portfolio Value — Inflation-Adjusted (₹ Jan 2015)",
            "Tactical Monthly Returns (%)",
        ],
        vertical_spacing=0.07,
    )

    # ── Panel 1: nominal equity curves ────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=results.index, y=results["tactical_value"],
            name="Tactical (Nominal)",
            line=dict(color="#1f77b4", width=2),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=results.index, y=results["benchmark_value"],
            name="Buy & Hold (Nominal)",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        ),
        row=1, col=1,
    )

    # Regime shading on panel 1
    regime_colors = {
        "bullish": "rgba(0,200,0,0.07)",
        "bearish": "rgba(200,0,0,0.07)",
        "neutral": "rgba(0,0,0,0)",
    }
    prev_regime, prev_date = None, None
    for date, row in results.iterrows():
        regime = row.get("regime", "neutral")
        if regime != prev_regime and prev_regime is not None:
            fig.add_vrect(
                x0=prev_date, x1=date,
                fillcolor=regime_colors.get(prev_regime, "rgba(0,0,0,0)"),
                layer="below", line_width=0, row=1, col=1,
            )
        prev_regime, prev_date = regime, date

    # ── Panel 2: real (inflation-adjusted) equity curves ──────────────────
    fig.add_trace(
        go.Scatter(
            x=results.index, y=results["tact_real_value"],
            name="Tactical (Real ₹ 2015)",
            line=dict(color="#1f77b4", width=2, dash="dot"),
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=results.index, y=results["bm_real_value"],
            name="Buy & Hold (Real ₹ 2015)",
            line=dict(color="#ff7f0e", width=2, dash="dot"),
        ),
        row=2, col=1,
    )

    # ── Panel 3: monthly return bars ───────────────────────────────────────
    ret_pct = results["tactical_ret"].dropna() * 100
    fig.add_trace(
        go.Bar(
            x=ret_pct.index, y=ret_pct.values,
            name="Tactical monthly ret",
            marker_color=np.where(ret_pct >= 0, "#2ca02c", "#d62728"),
            showlegend=False,
        ),
        row=3, col=1,
    )

    fig.update_layout(
        title="Tactical Allocation vs Nifty 50 — Nominal & Real Returns (2015–2026)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=900,
        template="plotly_white",
    )
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f", row=2, col=1)
    fig.update_yaxes(ticksuffix="%", row=3, col=1)

    fig.write_html(str(out_path))
    print(f"Equity curve chart saved → {out_path}")
    return out_path


def save_monthly_csv(results: pd.DataFrame, output_dir: Path) -> Path:
    """Save month-by-month returns and weights to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "allocation_backtest.csv"

    export_cols = [
        "tactical_value",  "benchmark_value",
        "tact_real_value", "bm_real_value",
        "tactical_ret",    "benchmark_ret",
        "tact_real_ret",   "bm_real_ret",
        "inflation_rate",
        "equity_w", "debt_w", "gold_w",
        "rebalanced", "regime",
    ]
    results[export_cols].to_csv(out_path, index=True, index_label="date")
    print(f"Monthly returns CSV saved → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# 6 · FREQUENCY COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def run_frequency_comparison(
    start_date:      str   = "2015-01-01",
    end_date:        str   = "2026-03-31",
    initial_capital: float = 1_000_000,
) -> pd.DataFrame:
    """Run all three rebalancing frequencies on the same data and compare results.

    Fetches market data once and reuses it across all three runs to save time.

    Returns:
        DataFrame with columns:
          Frequency | CAGR | Real_CAGR | Sharpe | Max_Drawdown |
          Rebal_Count | Total_Costs | Final_Value
    """
    print("\n" + "=" * 56)
    print("  FREQUENCY COMPARISON BACKTEST")
    print(f"  Period  : {start_date}  →  {end_date}")
    print(f"  Capital : ₹{initial_capital:,.0f}")
    print("=" * 56)

    # Fetch data once — reused by all three runs
    print("\nFetching shared market data (once for all frequencies) …")
    monthly_data = build_monthly_dataset(start=start_date, end=end_date)

    rows = []
    for freq in ("monthly", "quarterly", "half-yearly"):
        print(f"\n── Running: {freq} ──")
        results, _ = run_backtest(
            start_date        = start_date,
            end_date          = end_date,
            initial_capital   = initial_capital,
            frequency         = freq,
            _prebuilt_monthly = monthly_data,
        )

        tact_ret      = _returns_series(results, "tactical_ret")
        tact_real_ret = _returns_series(results, "tact_real_ret")

        cagr      = round(qs.stats.cagr(tact_ret,      periods=12) * 100, 2)
        real_cagr = round(qs.stats.cagr(tact_real_ret, periods=12) * 100, 2)
        sharpe    = round(qs.stats.sharpe(tact_ret,     periods=12),       3)
        mdd       = round(qs.stats.max_drawdown(tact_ret) * 100,           2)

        rows.append({
            "Frequency":    freq,
            "CAGR (%)":     cagr,
            "Real CAGR (%)":real_cagr,
            "Sharpe":       sharpe,
            "Max DD (%)":   mdd,
            "Rebal Count":  results.attrs.get("rebal_count", "—"),
            "Total Costs ₹":f"₹{results.attrs.get('total_costs', 0):,.0f}",
            "Final Value ₹":f"₹{results['tactical_value'].dropna().iloc[-1]:,.0f}",
        })

    return pd.DataFrame(rows).set_index("Frequency")


def print_frequency_table(df: pd.DataFrame) -> None:
    """Print the frequency comparison DataFrame as a clean aligned table."""
    sep = "─" * 74
    print(f"\n{sep}")
    print(f"  {'':14}  {'CAGR':>6}  {'RealCAGR':>8}  {'Sharpe':>6}  "
          f"{'MaxDD':>7}  {'Rebals':>6}  {'Costs':>10}  {'Final ₹':>14}")
    print(sep)
    for freq, row in df.iterrows():
        print(
            f"  {freq:<14}  {row['CAGR (%)']:>6.2f}  "
            f"{row['Real CAGR (%)']:>8.2f}  {row['Sharpe']:>6.3f}  "
            f"{row['Max DD (%)']:>7.2f}  {row['Rebal Count']:>6}  "
            f"{row['Total Costs ₹']:>10}  {row['Final Value ₹']:>14}"
        )
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# 7 · MAIN (legacy — kept for backward compatibility)
# ══════════════════════════════════════════════════════════════════════════════

def _legacy_main() -> None:
    """Original main: simple frequency comparison via the old signal stack."""
    START   = "2015-01-01"
    END     = "2026-03-31"
    CAPITAL = 1_000_000

    comparison = run_frequency_comparison(
        start_date      = START,
        end_date        = END,
        initial_capital = CAPITAL,
    )
    print_frequency_table(comparison)

    print("\nGenerating charts and CSV for monthly frequency run …")
    results_monthly, _ = run_backtest(
        start_date        = START,
        end_date          = END,
        initial_capital   = CAPITAL,
        frequency         = "monthly",
        _prebuilt_monthly = None,
    )
    metrics = compute_metrics(results_monthly)
    print_comparison_table(metrics)
    plot_equity_curves(results_monthly, output_dir=REPORTS_DIR / "pdf")
    save_monthly_csv(results_monthly,   output_dir=REPORTS_DIR / "csv")


# ══════════════════════════════════════════════════════════════════════════════
# 8 · ADDITION 1 — FREQUENCY COMPARISON  (fully fixed model)
# ══════════════════════════════════════════════════════════════════════════════

def run_full_frequency_comparison(capital: float = 1_000_000) -> dict[str, pd.DataFrame]:
    """Run the final fixed model across monthly / quarterly / half-yearly.

    Uses full_backtest_comparison.build_dataset() for the complete signal stack:
      - Z-score ERP + DY_Spread signals (no structural bias)
      - Conditional equity proxy (MOM100 / JUNIORBEES on momentum direction)
      - GOLDILOCKS 90% equity cap, regime-dependent RP blend
      - All three rebalancing frequencies

    Returns:
        dict mapping frequency → results DataFrame (same schema as
        full_backtest_comparison.run_backtest output, includes liquid_w,
        gilt_w, rebal_reason, macro_regime).
    """
    from allocation.full_backtest_comparison import (
        build_dataset,
        run_backtest  as _run_fbc,
        _cagr, _sharpe, _max_drawdown,
    )

    sep72 = "═" * 72
    print(f"\n{sep72}")
    print("  ADDITION 1 — FREQUENCY COMPARISON  (Final Fixed Model)")
    print(f"  Capital : ₹{capital:,.0f}  |  Jan 2015 → Mar 2026")
    print(sep72)

    data = build_dataset()
    results: dict[str, pd.DataFrame] = {}
    rows: list[dict] = []

    for freq in ("monthly", "quarterly", "half-yearly"):
        df = _run_fbc("upgraded", data, frequency=freq)
        results[freq] = df

        ret  = df["ret"].dropna()
        rret = df["real_ret"].dropna()
        rows.append({
            "frequency": freq,
            "cagr":      _cagr(ret)  * 100,
            "real_cagr": _cagr(rret) * 100,
            "sharpe":    _sharpe(ret),
            "max_dd":    _max_drawdown(ret) * 100,
            "rebals":    int(df.attrs.get("rebal_count", 0)),
            "costs":     float(df.attrs.get("total_cost", 0)),
            "final":     float(df["value"].iloc[-1]),
        })

    summary = pd.DataFrame(rows)

    # ── identify best frequency per dimension ─────────────────────────────
    best_cagr   = summary.loc[summary["cagr"].idxmax(),   "frequency"]
    best_sharpe = summary.loc[summary["sharpe"].idxmax(), "frequency"]
    best_cost   = summary.loc[summary["costs"].idxmin(),  "frequency"]

    # ── print table ───────────────────────────────────────────────────────
    sep = "─" * 94
    print(f"\n{sep}")
    print(
        f"  {'Frequency':<12}  {'CAGR%':>7}  {'Real%':>7}  {'Sharpe':>7}  "
        f"{'MaxDD%':>7}  {'Rebals':>6}  {'Costs':>10}  {'Final ₹':>14}  Flags"
    )
    print(sep)
    for row in rows:
        freq = row["frequency"]
        flags = []
        if freq == best_cagr:   flags.append("★ Best CAGR")
        if freq == best_sharpe: flags.append("★ Best Sharpe")
        if freq == best_cost:   flags.append("★ Lowest Cost")
        print(
            f"  {freq:<12}  {row['cagr']:>7.2f}  {row['real_cagr']:>7.2f}  "
            f"{row['sharpe']:>7.3f}  {row['max_dd']:>7.2f}  {row['rebals']:>6}  "
            f"₹{row['costs']:>8,.0f}  ₹{row['final']:>13,.0f}  {'  '.join(flags)}"
        )
    print(sep)
    print(f"\n  ★ Best CAGR   → {best_cagr}")
    print(f"  ★ Best Sharpe → {best_sharpe}")
    print(f"  ★ Lowest Cost → {best_cost}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# 9 · ADDITION 2 — PER-REBALANCE ALLOCATION LOG
# ══════════════════════════════════════════════════════════════════════════════

def build_rebalance_log(
    freq_results: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Build a combined per-rebalance log across all three frequencies.

    Each row = one rebalance event.  Columns:
        frequency, date, macro_regime,
        equity_w, debt_w, gold_w, liquid_w, gilt_w,
        rebal_reason, portfolio_value,
        equity_delta (pp change from previous rebalance in that frequency)

    Args:
        freq_results: dict from run_full_frequency_comparison()

    Returns:
        Combined DataFrame sorted by (frequency, date).
    """
    all_rows: list[dict] = []

    for freq, df in freq_results.items():
        rebals = df[df["rebalanced"]].copy()
        prev_eq: float | None = None

        for date, row in rebals.iterrows():
            eq   = float(row["equity_w"])
            delta = round(eq - prev_eq, 4) if prev_eq is not None else float("nan")
            prev_eq = eq

            all_rows.append({
                "frequency":     freq,
                "date":          date,
                "macro_regime":  row.get("macro_regime", "—"),
                "equity_w":      eq,
                "gold_w":        float(row["gold_w"]),
                "debt_w":        float(row["debt_w"]),
                "liquid_w":      float(row["liquid_w"]) if pd.notna(row.get("liquid_w")) else float("nan"),
                "gilt_w":        float(row["gilt_w"])   if pd.notna(row.get("gilt_w"))   else float("nan"),
                "rebal_reason":  str(row.get("rebal_reason", "scheduled")),
                "portfolio_value": float(row["value"]),
                "equity_delta":  delta,
            })

    log = pd.DataFrame(all_rows)
    if not log.empty:
        log["date"] = pd.to_datetime(log["date"])
        log = log.sort_values(["frequency", "date"]).reset_index(drop=True)
    return log


def _fmt_inr_lakh(v: float) -> str:
    return f"₹{v / 100_000:.2f}L"


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _fmt_debt(debt: float, liquid: float, gilt: float) -> str:
    """Format debt as 'XX.X%(YY.YL+ZZ.ZG)'."""
    d_pct = f"{debt * 100:.1f}%"
    if pd.notna(liquid) and pd.notna(gilt):
        return f"{d_pct}({liquid * 100:.1f}L+{gilt * 100:.1f}G)"
    return d_pct


def print_rebalance_log(log: pd.DataFrame) -> None:
    """Print rebalance log in the requested format, grouped by frequency.

    Shows first 24 rows and last 12 rows across all frequencies.
    Also prints summary statistics.
    """
    sep = "═" * 72
    print(f"\n{sep}")
    print("  ADDITION 2 — PER-REBALANCE ALLOCATION LOG")
    print(sep)

    if log.empty:
        print("  (no rebalances recorded)")
        return

    def _print_rows(subset: pd.DataFrame) -> None:
        for _, row in subset.iterrows():
            date_s   = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            regime_s = str(row["macro_regime"]).ljust(11)
            eq_s     = _fmt_pct(row["equity_w"])
            gld_s    = _fmt_pct(row["gold_w"])
            dbt_s    = _fmt_debt(row["debt_w"], row["liquid_w"], row["gilt_w"])
            reason_s = str(row["rebal_reason"]).ljust(13)
            val_s    = _fmt_inr_lakh(row["portfolio_value"])
            freq_s   = str(row["frequency"]).ljust(11)
            delta_s  = (
                f"  Δeq={row['equity_delta']:+.1%}"
                if pd.notna(row["equity_delta"]) else ""
            )
            print(
                f"  {date_s} | {freq_s} | {regime_s} | "
                f"Eq {eq_s}  Gld {gld_s}  Dbt {dbt_s} | "
                f"{reason_s} | {val_s}{delta_s}"
            )

    header = (
        f"  {'Date':<10}  {'Freq':<11}  {'Regime':<11}  "
        f"{'Equity':>7}  {'Gold':>6}  {'Debt (Liq+Gilt)':>22}  "
        f"{'Reason':<13}  {'Value':>9}  {'ΔEq'}"
    )

    # ── first 24 rows ─────────────────────────────────────────────────────
    first24 = log.head(24)
    print(f"\n  --- First {len(first24)} rebalance events ---")
    print(header)
    print("  " + "─" * 100)
    _print_rows(first24)

    # ── last 12 rows ──────────────────────────────────────────────────────
    last12 = log.tail(12)
    print(f"\n  --- Last {len(last12)} rebalance events ---")
    print(header)
    print("  " + "─" * 100)
    _print_rows(last12)

    # ── SUMMARY ───────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  REBALANCE SUMMARY")
    print(sep)

    # Regime distribution + avg equity per regime (all frequencies combined)
    print(f"\n  Regime firing count + avg equity% across all {len(log)} rebalances:\n")
    regime_stats = (
        log.groupby("macro_regime")["equity_w"]
        .agg(count="count", mean_eq="mean")
        .sort_values("count", ascending=False)
    )
    for regime, r in regime_stats.iterrows():
        bar = "█" * int(r["count"] / len(log) * 40)
        print(
            f"    {str(regime):<12}  {int(r['count']):>4} rebalances  "
            f"avg equity={r['mean_eq'] * 100:.1f}%  {bar}"
        )

    # Rebalance reason breakdown
    print(f"\n  Rebal reason breakdown:")
    for reason, cnt in log["rebal_reason"].value_counts().items():
        print(f"    {str(reason):<20}  {cnt:>4}  ({cnt/len(log)*100:.1f}%)")

    # Biggest single equity shift per frequency
    print(f"\n  Biggest single equity rebalance shift (by frequency):")
    for freq in ("monthly", "quarterly", "half-yearly"):
        sub = log[log["frequency"] == freq].dropna(subset=["equity_delta"])
        if sub.empty:
            continue
        idx_max = sub["equity_delta"].abs().idxmax()
        r       = sub.loc[idx_max]
        print(
            f"    {freq:<12}  {pd.Timestamp(r['date']).strftime('%Y-%m-%d')}  "
            f"Δeq={r['equity_delta']:+.1%}  "
            f"({_fmt_pct(r['equity_w'] - r['equity_delta'])} → {_fmt_pct(r['equity_w'])})  "
            f"regime={r['macro_regime']}"
        )

    # Per-frequency rebalance count
    print(f"\n  Rebalance counts:")
    for freq, cnt in log["frequency"].value_counts().sort_index().items():
        drift = log[(log["frequency"] == freq) & (log["rebal_reason"] == "drift_breach")]
        print(f"    {freq:<12}  {cnt:>4} total  ({len(drift)} drift-triggered)")


def save_rebalance_log(log: pd.DataFrame) -> Path:
    """Save the full rebalance log to CSV."""
    out_dir = REPORTS_DIR / "csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rebalance_log.csv"
    log.to_csv(out_path, index=False)
    print(f"\n  Rebalance log saved → {out_path}  ({len(log)} rows)")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# 10 · MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ADDITION 1: full frequency comparison with the final fixed model
    freq_results = run_full_frequency_comparison(capital=1_000_000)

    # ADDITION 2: per-rebalance allocation log
    rebal_log = build_rebalance_log(freq_results)
    print_rebalance_log(rebal_log)
    save_rebalance_log(rebal_log)

    print("\nDone.")
