"""
data/loaders.py
===============
Single source of truth for all data loading in quant-lab.

  - Nifty 50 and India VIX: loaded from local 1-minute CSV files,
    resampled to daily or monthly, and cached as Parquet.
  - Everything else: loaded directly from the Parquet cache
    populated by explore_data.py.

No script should call yfinance or FRED directly after this module exists.

Usage
-----
    from data.loaders import nifty_daily, nifty_monthly, vix_monthly
    from data.loaders import india10y, rbi_repo, iip, cpi

    s = nifty_daily()     # pd.Series, DatetimeIndex, daily close
    s = india10y()        # pd.Series, DatetimeIndex, monthly yield %
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import yfinance as yf

# ── constants (spec-defined) ──────────────────────────────────────────────────
NIFTY_CSV = os.path.expanduser("~/Downloads/NIFTY_1m_MASTER.csv")
VIX_CSV   = os.path.expanduser("~/Downloads/INDIA_VIX_MASTER.csv")
CACHE_DIR = "data/raw"

# Resolved cache root — works regardless of working directory
_CACHE = Path(__file__).resolve().parent / "raw"

# Map loader name → parquet filename (no extension) for non-CSV series
_PARQUET_MAP: dict[str, str] = {
    "brent":    "Brent",
    "india10y": "India10Y",
    "rbi_repo": "RBI_Repo",
    "iip":      "IIP",
    "cpi":      "CPI_India",
}

# CSV source file per name
_CSV_MAP: dict[str, str] = {
    "nifty": NIFTY_CSV,
    "vix":   VIX_CSV,
}

# yfinance-downloaded series: name → (ticker, start_date, cache_stem)
_YFINANCE_MAP: dict[str, tuple[str, str, str]] = {
    "gold":       ("GOLDBEES.NS",   "2014-01-01", "gold_inr"),
    # INR=X gives USD per INR → inverted to rupees per USD (higher = weaker rupee)
    "dxy":        ("INR=X",         "2000-01-01", "usdinr_monthly"),
    "liquidbees": ("LIQUIDBEES.NS", "2009-01-01", "liquidbees_monthly"),
    "ltgiltbees": ("LTGILTBEES.NS", "2018-01-01", "ltgiltbees_monthly"),
}

# Series that require 1/close inversion after yfinance download
_YFINANCE_INVERT: frozenset[str] = frozenset({"dxy"})


# ══════════════════════════════════════════════════════════════════════════════
# CORE LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_series(name: str, freq: str) -> pd.Series:
    """Load a named data series at the requested frequency.

    Parameters
    ----------
    name : str
        One of: "nifty", "vix", "dxy", "brent", "gold",
                "india10y", "rbi_repo", "iip", "cpi",
                "liquidbees", "ltgiltbees"
    freq : str
        "daily" or "monthly"

    Returns
    -------
    pd.Series
        DatetimeIndex, named after the series.

    Raises
    ------
    ValueError
        Unknown name or freq.
    FileNotFoundError
        Parquet cache missing for non-CSV series (run explore_data.py first).
    """
    name = name.lower()
    freq = freq.lower()

    if freq not in ("daily", "monthly"):
        raise ValueError(f"freq must be 'daily' or 'monthly', got '{freq}'")

    if name in _CSV_MAP:
        return _load_csv_series(name, freq)
    elif name in _PARQUET_MAP:
        return _load_parquet_series(name, freq)
    elif name in _YFINANCE_MAP:
        return _load_yfinance_series(name, freq)
    else:
        raise ValueError(
            f"Unknown series '{name}'. "
            f"Valid names: {sorted(list(_CSV_MAP) + list(_PARQUET_MAP) + list(_YFINANCE_MAP))}"
        )


# ── CSV path (nifty / vix) ────────────────────────────────────────────────────

def _load_csv_series(name: str, freq: str) -> pd.Series:
    """Load nifty or vix from local 1-minute CSV, cache the resampled result."""
    cache_path = _CACHE / f"{name}_{freq}.parquet"

    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        s  = df.iloc[:, 0].dropna()
        s.name = name
        return s

    csv_path = _CSV_MAP[name]
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            f"Place the 1-minute master CSV at that path and retry."
        )

    # Read 1-minute OHLCV
    raw = pd.read_csv(
        csv_path,
        parse_dates=[0],
        index_col=0,
        header=0,
    )
    raw.index.name = "datetime"
    raw.columns    = ["open", "high", "low", "close", "volume"]
    raw            = raw.sort_index()

    if freq == "daily":
        resampled = raw.resample("D").agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low",  "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        ).dropna(subset=["close"])
        s = resampled["close"].rename(name)

    else:  # monthly
        s = raw["close"].resample("ME").last().dropna().rename(name)

    s.index = pd.to_datetime(s.index)

    # Cache for next run
    _CACHE.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(cache_path)

    return s


# ── yfinance path (gold / other downloaded series) ───────────────────────────

def _load_yfinance_series(name: str, freq: str) -> pd.Series:
    """Download a series from yfinance once, cache as Parquet, reload on next run."""
    ticker, start, cache_stem = _YFINANCE_MAP[name]
    cache_path = _CACHE / f"{cache_stem}.parquet"

    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        s  = df.iloc[:, 0].dropna()
        s.index = pd.to_datetime(s.index)
        s.name  = name
    else:
        print(f"    downloading {ticker} from yfinance …")
        raw = yf.download(ticker, start=start, end="2026-03-31",
                          auto_adjust=True, progress=False)
        if raw.empty:
            raise ValueError(f"yfinance returned no data for {ticker}")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)
        s = raw["Close"].dropna().rename(name)
        s.index = pd.to_datetime(s.index)
        # Invert series where yfinance gives the reciprocal (e.g. INR=X → USDINR)
        if name in _YFINANCE_INVERT:
            s = (1.0 / s).rename(name)
        _CACHE.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_parquet(cache_path)

    if freq == "monthly":
        if _is_daily(s):
            s = s.resample("ME").last().dropna()
    elif freq == "daily":
        pass  # already daily

    return s


# ── Parquet path (all other series) ──────────────────────────────────────────

def _load_parquet_series(name: str, freq: str) -> pd.Series:
    """Load a series from the explore_data.py Parquet cache."""
    file_stem   = _PARQUET_MAP[name]
    cache_path  = _CACHE / f"{file_stem}.parquet"

    if not cache_path.exists():
        raise FileNotFoundError(
            f"Parquet cache not found: {cache_path}\n"
            "Run explore_data.py first to populate data/raw/ cache."
        )

    df = pd.read_parquet(cache_path)
    s  = df.iloc[:, 0].dropna()
    s.index = pd.to_datetime(s.index)
    s.name  = name

    if freq == "monthly" and _is_daily(s):
        s = s.resample("ME").last().dropna()
    elif freq == "daily" and not _is_daily(s):
        # Monthly series requested at daily freq — forward-fill to daily grid
        s = s.resample("D").ffill().dropna()

    return s


def _is_daily(s: pd.Series) -> bool:
    """Heuristic: series is daily if median gap between observations < 5 days."""
    if len(s) < 2:
        return False
    gaps = s.index.to_series().diff().dropna()
    return gaps.median().days < 5


# ══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def nifty_daily()   -> pd.Series: return load_series("nifty",    "daily")
def nifty_monthly() -> pd.Series: return load_series("nifty",    "monthly")
def vix_daily()     -> pd.Series: return load_series("vix",      "daily")
def vix_monthly()   -> pd.Series: return load_series("vix",      "monthly")
def dxy_daily()          -> pd.Series: return load_series("dxy",        "daily")
def dxy_monthly()        -> pd.Series: return load_series("dxy",        "monthly")
def liquidbees_monthly() -> pd.Series: return load_series("liquidbees", "monthly")
def ltgiltbees_monthly() -> pd.Series: return load_series("ltgiltbees", "monthly")
def brent_daily()   -> pd.Series: return load_series("brent",    "daily")
def gold_daily()    -> pd.Series: return load_series("gold",     "daily")
def gold_monthly()  -> pd.Series: return load_series("gold",     "monthly")
def india10y()      -> pd.Series: return load_series("india10y", "monthly")
def rbi_repo()      -> pd.Series: return load_series("rbi_repo", "monthly")
def iip()           -> pd.Series: return load_series("iip",      "monthly")
def cpi()           -> pd.Series: return load_series("cpi",      "monthly")


# ══════════════════════════════════════════════════════════════════════════════
# SMOKE TEST
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        ("nifty_daily",   nifty_daily),
        ("nifty_monthly", nifty_monthly),
        ("vix_monthly",   vix_monthly),
        ("gold_monthly",  gold_monthly),
        ("india10y",      india10y),
        ("rbi_repo",      rbi_repo),
    ]
    all_ok = True
    for label, fn in tests:
        try:
            s = fn()
            tail = s.tail(3)
            print(f"\n{label}() — {len(s)} rows, last={s.index[-1].date()}")
            print(tail.to_string())
        except FileNotFoundError as e:
            print(f"\n[MISSING] {label}(): {e}")
            all_ok = False
        except Exception as e:
            print(f"\n[ERROR]   {label}(): {e}")
            all_ok = False
    print("\n" + ("ALL OK" if all_ok else "SOME LOADERS FAILED — see above"))
