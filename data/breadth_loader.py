"""
data/breadth_loader.py
======================
Compute Nifty 50 market breadth: % of constituents above their 200d SMA.

Fetches and caches daily prices for all 50 current constituents.
Recomputes from cache if all individual caches are < 7 days old;
otherwise re-downloads any stale/missing constituents.

KNOWN LIMITATION: uses current (point-in-time 2026) constituents for the
full 2015-2026 backtest. Stocks removed from Nifty 50 due to poor
performance are absent, introducing mild survivorship bias. Not correctable
without paid point-in-time index membership data.

Usage:
    from data.breadth_loader import load_breadth_monthly
    s = load_breadth_monthly()   # pd.Series, month-end index, 0.0–1.0
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# ── paths ─────────────────────────────────────────────────────────────────────
_BREADTH_DIR   = Path(__file__).resolve().parent / "raw" / "breadth"
_SUMMARY_CACHE = _BREADTH_DIR / "breadth_monthly.parquet"
_CACHE_MAX_DAYS = 7

FETCH_START = "2013-01-01"   # extra history for 200d SMA warm-up
FETCH_END   = "2026-03-31"

# ── Nifty 50 constituents (current as of March 2026) ─────────────────────────
# Survivorship-bias note above applies.
NIFTY50_TICKERS: list[str] = [
    "ADANIENT.NS",   "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS",   "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BEL.NS",        "BPCL.NS",       "BHARTIARTL.NS", "BRITANNIA.NS",
    "CIPLA.NS",      "COALINDIA.NS",  "DRREDDY.NS",    "EICHERMOT.NS",
    "GRASIM.NS",     "HCLTECH.NS",    "HDFCBANK.NS",   "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS",   "HINDUNILVR.NS", "ICICIBANK.NS",
    "INDUSINDBK.NS", "INFY.NS",       "ITC.NS",        "JSWSTEEL.NS",
    "KOTAKBANK.NS",  "LT.NS",         "LTIM.NS",       "M&M.NS",
    "MARUTI.NS",     "NESTLEIND.NS",  "NTPC.NS",       "ONGC.NS",
    "POWERGRID.NS",  "RELIANCE.NS",   "SBILIFE.NS",    "SBIN.NS",
    "SHRIRAMFIN.NS", "SUNPHARMA.NS",  "TATACONSUM.NS", "TATAMOTORS.NS",
    "TATASTEEL.NS",  "TCS.NS",        "TECHM.NS",      "TITAN.NS",
    "ULTRACEMCO.NS", "WIPRO.NS",
]


# ── cache helpers ─────────────────────────────────────────────────────────────

def _constituent_cache_path(ticker: str) -> Path:
    safe = ticker.replace("^", "").replace(".", "_").replace("&", "_")
    return _BREADTH_DIR / f"{safe}.parquet"


def _is_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    return age < timedelta(days=_CACHE_MAX_DAYS)


def _load_constituent(ticker: str) -> pd.Series | None:
    """Return cached daily close for ticker, or None if missing/stale."""
    p = _constituent_cache_path(ticker)
    if not _is_fresh(p):
        return None
    try:
        df = pd.read_parquet(p)
        return df.iloc[:, 0].dropna()
    except Exception:
        return None


def _fetch_and_cache_constituent(ticker: str) -> pd.Series | None:
    """Download ticker from yfinance, cache to parquet, return Series."""
    try:
        raw = yf.download(
            ticker, start=FETCH_START, end=FETCH_END,
            auto_adjust=True, progress=False,
        )
        if raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)
        s = raw["Close"].dropna().rename(ticker)
        s.index = pd.to_datetime(s.index)
        _BREADTH_DIR.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_parquet(_constituent_cache_path(ticker))
        return s
    except Exception:
        return None


# ── main computation ──────────────────────────────────────────────────────────

def load_breadth_monthly(
    force_recompute: bool = False,
) -> pd.Series:
    """Load (or compute) monthly Nifty 50 breadth: fraction of stocks above 200d SMA.

    Returns
    -------
    pd.Series
        Month-end DatetimeIndex, values in [0, 1].
        0.0 = all stocks below 200d SMA; 1.0 = all above.
        Name = "breadth_pct".
    """
    # Return cached summary if fresh and not forced
    if not force_recompute and _is_fresh(_SUMMARY_CACHE):
        df = pd.read_parquet(_SUMMARY_CACHE)
        s  = df.iloc[:, 0].dropna()
        s.index = pd.to_datetime(s.index)
        s.name  = "breadth_pct"
        print(f"  ✓ Breadth: {len(s)} months (from cache)")
        return s

    # Load or download each constituent
    _BREADTH_DIR.mkdir(parents=True, exist_ok=True)
    price_dict: dict[str, pd.Series] = {}
    n_downloaded = 0

    print(f"  Fetching/caching {len(NIFTY50_TICKERS)} Nifty 50 constituents …")
    for i, ticker in enumerate(NIFTY50_TICKERS):
        s = _load_constituent(ticker)
        if s is None:
            s = _fetch_and_cache_constituent(ticker)
            n_downloaded += 1
            if n_downloaded % 10 == 0:
                time.sleep(0.5)   # brief pause every 10 downloads
        if s is not None and len(s) >= 200:
            price_dict[ticker] = s
        if (i + 1) % 10 == 0:
            print(f"    … {i + 1}/{len(NIFTY50_TICKERS)} done "
                  f"({len(price_dict)} valid)")

    n_valid = len(price_dict)
    print(f"  ✓ {n_valid}/{len(NIFTY50_TICKERS)} constituents loaded")
    if n_valid < 30:
        raise RuntimeError(
            f"Only {n_valid} constituents loaded — need at least 30 for reliable breadth."
        )

    # Build a daily DataFrame of all closes
    all_closes = pd.DataFrame(price_dict)
    all_closes.index = pd.to_datetime(all_closes.index)
    all_closes = all_closes.sort_index()

    # For each month-end, compute fraction above 200d SMA
    month_ends = pd.date_range(
        start=all_closes.index[0] + pd.DateOffset(days=200),
        end=all_closes.index[-1],
        freq="ME",
    )

    records: list[dict] = []
    for me in month_ends:
        hist = all_closes.loc[:me]
        if len(hist) < 200:
            continue
        last_close = hist.iloc[-1]
        sma200     = hist.iloc[-200:].mean()
        flags      = (last_close > sma200).dropna()
        if len(flags) < 30:
            continue
        breadth = float(flags.sum() / len(flags))
        records.append({"date": me, "breadth_pct": breadth})

    breadth_series = (
        pd.DataFrame(records)
        .set_index("date")["breadth_pct"]
        .rename("breadth_pct")
    )
    breadth_series.index = pd.to_datetime(breadth_series.index)

    # Cache the monthly summary
    breadth_series.to_frame().to_parquet(_SUMMARY_CACHE)
    print(f"  ✓ Breadth computed: {len(breadth_series)} months "
          f"({breadth_series.index[0].date()} → {breadth_series.index[-1].date()})")
    return breadth_series


# ── smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    s = load_breadth_monthly()
    print(f"\nbreadth_monthly() — {len(s)} months, last={s.index[-1].date()}")
    print(s.tail(6).to_string())
    below_40 = (s < 0.40).sum()
    above_60 = (s > 0.60).sum()
    print(f"\nMonths breadth < 40% (narrow/bear): {below_40}  "
          f"({below_40/len(s)*100:.1f}%)")
    print(f"Months breadth > 60% (broad/bull):  {above_60}  "
          f"({above_60/len(s)*100:.1f}%)")
