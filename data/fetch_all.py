"""Pre-populate the local price cache used by tactical_model.py and backtest.py.

Run this script once (and refresh monthly) to avoid depending on a live yfinance
connection every time the model or backtest is executed.

Usage:
    cd quant-lab
    python data/fetch_all.py

Output:
    data/cache/<TICKER>_daily.parquet   — daily OHLCV (Close column used by model)

Symbols fetched:
    ^NSEI            Nifty 50 index
    MOM100.NS        Nifty 200 Momentum 30 ETF (bullish equity proxy)
    JUNIORBEES.NS    Junior BeES ETF / Nifty Next-50 (bearish/defensive equity proxy)
    LOWVOLIETF.NS    Nifty Low Vol 30 ETF (defensive equity for bearish-REFLATION)
    ^NSEBANK         Bank Nifty index
    GOLDBEES.NS      Gold BeES ETF (gold proxy)
    LIQUIDBEES.NS    Liquid BeES ETF (debt/cash proxy)
    ^INDIAVIX        India VIX (volatility)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Symbols to fetch ───────────────────────────────────────────────────────────
SYMBOLS = {
    "^NSEI":         "Nifty 50",
    "MOM100.NS":     "Momentum ETF (MOM100)",
    "JUNIORBEES.NS": "Junior BeES (Nifty Next-50, defensive equity proxy)",
    "LOWVOLIETF.NS": "Nifty Low Vol 30 ETF (defensive equity for bearish-REFLATION)",
    "^NSEBANK":      "Bank Nifty",
    "GOLDBEES.NS":   "Gold BeES",
    "LIQUIDBEES.NS": "Liquid BeES (debt proxy)",
    "^INDIAVIX":     "India VIX",
}

FETCH_START   = "2013-01-01"   # enough history for 200-day SMA + 60-month rolling
MAX_RETRIES   = 3
BASE_DELAY    = 2.0            # seconds; doubles on each retry


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_name(ticker: str) -> str:
    return ticker.replace("^", "").replace(".", "_")


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{_safe_name(ticker)}_daily.parquet"


def fetch_with_retry(ticker: str, label: str) -> pd.Series | None:
    """Download daily closes with exponential backoff; return None on failure."""
    delay = BASE_DELAY
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = yf.download(ticker, start=FETCH_START, auto_adjust=True, progress=False)
            if raw.empty:
                raise ValueError("empty response")
            close = raw["Close"].squeeze().dropna()
            close.name = ticker
            return close
        except Exception as exc:
            print(f"    attempt {attempt}/{MAX_RETRIES} failed: {exc}")
            if attempt < MAX_RETRIES:
                print(f"    retrying in {delay:.0f}s …")
                time.sleep(delay)
                delay *= 2
    return None


def summarise(close: pd.Series) -> str:
    start = close.index[0].strftime("%Y-%m-%d")
    end   = close.index[-1].strftime("%Y-%m-%d")
    return f"{len(close)} days  [{start} → {end}]  last={close.iloc[-1]:.2f}"


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  quant-lab / data / fetch_all.py")
    print(f"  Fetching {len(SYMBOLS)} symbols → {CACHE_DIR}")
    print("=" * 60)

    success, failed = [], []

    for ticker, label in SYMBOLS.items():
        cache = _cache_path(ticker)
        print(f"\n[{label}]  {ticker}")

        close = fetch_with_retry(ticker, label)

        if close is not None:
            close.to_frame().to_parquet(cache)
            print(f"  ✓ saved → {cache.name}   {summarise(close)}")
            success.append(ticker)
        else:
            # Try to preserve existing cache so partial runs don't break the model
            if cache.exists():
                age = (time.time() - cache.stat().st_mtime) / 86_400
                print(f"  ✗ fetch failed — keeping existing cache ({age:.0f}d old)")
            else:
                print(f"  ✗ fetch failed — no cache created")
            failed.append(ticker)

        time.sleep(0.5)   # polite delay between symbols

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  Done:  {len(success)} succeeded,  {len(failed)} failed")
    if failed:
        print(f"  Failed tickers: {', '.join(failed)}")
        print("  These will fall back to stale cache or raise errors in model.")
    print("=" * 60)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
