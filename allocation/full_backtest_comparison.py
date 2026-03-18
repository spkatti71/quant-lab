"""Full 10-year backtest comparison — Jan 2015 to Mar 2026.

Three strategies:
  1. Simple model   — TacticalModel(institutional_grade=False)
                       PE bands, ERP, 200-DMA momentum, gold trend
  2. Upgraded model — TacticalModel(institutional_grade=True)
                       Regime detection (GDP proxy), 5 weighted signals,
                       DY_Spread, debt split (liquid/gilt), risk parity tilt
  3. Benchmark      — Nifty 50 buy-and-hold (^NSEI)

Three rebalancing frequencies: monthly | quarterly | half-yearly
Capital: ₹10,00,000

Outputs:
  · Side-by-side metrics table    (CAGR, Real CAGR, Sharpe, Max DD, Best/Worst Year, Final Value)
  · Year-by-year returns table    (2015–2025 + 2026 YTD)
  · Regime distribution table     (% time in each macro regime)
  · Frequency comparison table    (3 frequencies × upgraded model)
  · HTML equity chart             reports/pdf/full_backtest_comparison.html
"""

from __future__ import annotations

import io
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import quantstats as qs
import requests
import yfinance as yf
from plotly.subplots import make_subplots

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_RAW_DIR, REPORTS_DIR, DEFAULT_BROKERAGE, DRIFT_BREACH_THRESHOLD
from allocation.tactical_model import (
    TacticalModel, TacticalSignals, AllocationResult,
    fetch_cpi_monthly, fetch_gdp_growth, fetch_rbi_repo_monthly,
    gilt_proxy_return,
    _CACHE_DIR,
)
import data.loaders as loaders
from data.breadth_loader import load_breadth_monthly

warnings.filterwarnings("ignore")

# ── constants ─────────────────────────────────────────────────────────────────
START       = "2015-01-01"
END         = "2026-03-31"
DAILY_START = "2013-01-01"    # extra history for 200-DMA warm-up
CAPITAL     = 1_000_000       # ₹10,00,000
LIQUID_RET      = 0.005       # 6% p.a. → 0.5%/month (synthetic debt floor)
RF_MONTHLY      = LIQUID_RET  # risk-free rate for Sharpe (liquid fund floor)
BROKERAGE       = DEFAULT_BROKERAGE
GOLD_RETURN_CAP = 0.08        # +8%/month cap on gold upside (~1.5σ above mean)

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept":      "application/json, text/plain, */*",
    "Referer":     "https://www.nseindia.com/",
}

REGIME_COLORS = {
    "GOLDILOCKS":  "rgba(0, 180, 0, 0.10)",
    "REFLATION":   "rgba(200, 160, 0, 0.10)",
    "STAGFLATION": "rgba(200, 0, 0, 0.10)",
    "DEFLATION":   "rgba(0, 80, 200, 0.10)",
    "UNKNOWN":     "rgba(120, 120, 120, 0.05)",
}


# ══════════════════════════════════════════════════════════════════════════════
# 1 · DATA FETCHING
# ══════════════════════════════════════════════════════════════════════════════

def _load_cache(ticker: str) -> pd.Series | None:
    safe  = ticker.replace("^", "").replace(".", "_")
    cache = _CACHE_DIR / f"{safe}_daily.parquet"
    if not cache.exists():
        return None
    try:
        df = pd.read_parquet(cache)
        return df.iloc[:, 0].dropna()
    except Exception:
        return None


def _fetch_daily(ticker: str) -> pd.Series:
    cached = _load_cache(ticker)
    if cached is not None and len(cached) > 100:
        return cached
    print(f"    downloading {ticker} from yfinance …")
    df = yf.download(ticker, start=DAILY_START, end=END, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data for {ticker}")
    return df["Close"].squeeze().dropna()


def fetch_nifty_pe_and_dy(start: str = START, end: str = END) -> pd.DataFrame:
    """Fetch Nifty PE and Dividend Yield from NSE archives, month by month.

    Returns DataFrame with columns Nifty_PE and Div_Yield (month-end index).
    Saves to data/raw/nifty_pe_dy.csv on success for future re-use.
    """
    cache_csv = DATA_RAW_DIR / "nifty_pe_dy.csv"
    if cache_csv.exists():
        try:
            df = pd.read_csv(cache_csv, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index).to_period("M").to_timestamp("M")
            if len(df) >= 60 and "Nifty_PE" in df.columns and "Div_Yield" in df.columns:
                print(f"  ✓ PE+DY loaded from cache ({len(df)} months)")
                return df
        except Exception:
            pass

    start_dt  = pd.Timestamp(start)
    end_dt    = pd.Timestamp(end)
    month_ends = pd.date_range(start=start_dt, end=end_dt, freq="BME")
    print(f"  Fetching Nifty PE + DY from NSE archives ({len(month_ends)} months) …")

    records: list[dict] = []
    for i, dt in enumerate(month_ends):
        url = (
            "https://archives.nseindia.com/content/indices/"
            f"ind_close_all_{dt.strftime('%d%m%Y')}.csv"
        )
        try:
            resp = requests.get(url, headers=NSE_HEADERS, timeout=15)
            resp.raise_for_status()
            df_day  = pd.read_csv(io.StringIO(resp.text))
            idx_col = df_day.columns[0]
            row     = df_day[df_day[idx_col].astype(str).str.strip().str.upper() == "NIFTY 50"]
            if row.empty:
                continue

            pe_col = next((c for c in df_day.columns if "p/e" in c.lower()), None)
            dy_col = next(
                (c for c in df_day.columns
                 if "div" in c.lower() and "yield" in c.lower()),
                next((c for c in df_day.columns if "div" in c.lower()), None),
            )

            pe_val = pd.to_numeric(row[pe_col].values[0], errors="coerce") if pe_col else np.nan
            dy_val = pd.to_numeric(row[dy_col].values[0], errors="coerce") if dy_col else np.nan

            if not np.isnan(pe_val):
                records.append({"date": dt, "Nifty_PE": float(pe_val), "Div_Yield": float(dy_val)})
        except Exception:
            pass

        if (i + 1) % 24 == 0:
            print(f"    … {i + 1}/{len(month_ends)} months done")
        time.sleep(0.15)

    if len(records) < 10:
        raise ValueError(f"Too few NSE records ({len(records)}). Archives may be blocked.")

    df = pd.DataFrame(records).set_index("date").sort_index()
    df.index = df.index.to_period("M").to_timestamp("M")
    df = df.reindex(
        pd.date_range(start=start_dt, end=end_dt, freq="ME")
    ).ffill()

    # Save for next run
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv)
    print(f"  ✓ NSE PE+DY fetched ({len(df)} months) — saved to {cache_csv.name}")
    return df


def fetch_gsec_monthly(start: str = DAILY_START, end: str = END) -> pd.Series:
    """Fetch India 10Y G-Sec yield from FRED (INDIRLTLT01STM)."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIRLTLT01STM"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df    = pd.read_csv(io.StringIO(resp.text), header=0)
    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    vals  = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s     = pd.Series(vals.values, index=dates, name="GSec").dropna()
    s     = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    s.index = s.index.to_period("M").to_timestamp("M")
    return s


def _check_proxy_quality(
    proxy_daily: pd.Series,
    nsei_daily:  pd.Series,
    name:        str,
    start:       str = START,
) -> tuple[bool, str]:
    """Validate defensive equity proxy: coverage + correlation vs Nifty.

    Returns (is_good, reason_string).
    Passes if correlation >= 0.85 AND missing months <= 20%.
    """
    proxy_m = proxy_daily.resample("ME").last()[start:].pct_change().dropna()
    nsei_m  = nsei_daily.resample("ME").last()[start:].pct_change().dropna()
    common  = proxy_m.index.intersection(nsei_m.index)

    if len(common) < 24:
        return False, f"only {len(common)} months of data (< 24)"

    full_range   = pd.date_range(common[0], common[-1], freq="ME")
    missing_pct  = (len(full_range) - len(common)) / len(full_range) * 100
    corr         = float(proxy_m.loc[common].corr(nsei_m.loc[common]))

    print(
        f"    {name}: {common[0].date()} → {common[-1].date()}, "
        f"{len(common)} months, missing={missing_pct:.1f}%, corr={corr:.3f}"
    )

    if corr < 0.85:
        return False, f"low Nifty correlation ({corr:.3f} < 0.85)"
    if missing_pct > 20:
        return False, f"too many missing months ({missing_pct:.1f}% > 20%)"
    return True, f"OK (corr={corr:.3f}, missing={missing_pct:.1f}%)"


def build_dataset() -> dict:
    """Fetch and assemble all data for the 3-strategy backtest.

    Returns a dict with:
        monthly   — pd.DataFrame, month-end index, all model columns
        nsei_daily, gold_daily — daily price Series
        cpi_series  — monthly CPI index levels (for regime)
        gsec_series — monthly G-Sec yield % (full history incl. warm-up)
        gdp_series  — annual GDP growth % (for earnings proxy)
        pe_series   — monthly Nifty PE
        dy_series   — monthly Nifty dividend yield %
    """
    sep = "=" * 60
    print(f"\n{sep}\n  FETCHING DATA\n{sep}")

    # ── Daily prices ───────────────────────────────────────────────────────
    print("\nLoading daily prices …")
    nsei_daily = loaders.nifty_daily()
    gold_daily = loaders.gold_daily()
    try:
        vix_daily = loaders.vix_daily()
    except Exception:
        vix_daily = None
        print("  ⚠ VIX unavailable")

    # Momentum ETF (optional — fall back to Nifty)
    mom_daily = None
    for tk in ("MOM100.NS", "NIFTYMOM30.NS"):
        try:
            mom_daily = _fetch_daily(tk)
            print(f"  ✓ Momentum proxy: {tk}")
            break
        except Exception:
            continue
    if mom_daily is None:
        mom_daily = nsei_daily.copy()
        print("  ⚠ Momentum ETF unavailable — using Nifty as proxy")

    # Defensive equity proxy — quality-gated with fallback chain
    print("\n  Checking defensive equity proxy quality:")
    junior_daily: pd.Series | None = None
    junior_label = ""

    for _tk, _label in [("JUNIORBEES.NS", "JUNIORBEES.NS"), ("NIFTYNXT50.NS", "NIFTYNXT50.NS")]:
        try:
            _raw = _fetch_daily(_tk)
            _ok, _reason = _check_proxy_quality(_raw, nsei_daily, _tk)
            if _ok:
                junior_daily = _raw
                junior_label = f"{_tk} ({_reason})"
                print(f"  ✓ Using {_tk} as defensive proxy")
                break
            else:
                print(f"  ⚠ {_tk}: {_reason} — trying next fallback")
        except Exception as _e:
            print(f"  ⚠ {_tk}: fetch failed ({_e}) — trying next fallback")

    if junior_daily is None:
        # Last resort: synthetic — Nifty with small size premium
        junior_daily = nsei_daily * 1.05
        junior_label = "^NSEI×1.05 synthetic (all proxies failed quality check)"
        print(f"  ⚠ All proxies failed — using ^NSEI×1.05 synthetic defensive proxy")

    # Low-volatility ETF — defensive equity for bearish-REFLATION months
    lowvol_daily: pd.Series | None = None
    for _tk in ("LOWVOLIETF.NS", "NIFTYQLITY.NS"):
        try:
            _raw = _fetch_daily(_tk)
            _ok, _reason = _check_proxy_quality(_raw, nsei_daily, _tk)
            if _ok:
                lowvol_daily = _raw
                print(f"  ✓ Low-vol proxy: {_tk} ({_reason})")
                break
            else:
                print(f"  ⚠ {_tk}: {_reason} — trying next")
        except Exception as _e:
            print(f"  ⚠ {_tk}: fetch failed ({_e}) — trying next")

    if lowvol_daily is None:
        # Fall back to JUNIORBEES (already quality-checked)
        lowvol_daily = junior_daily
        print("  ⚠ Low-vol ETF unavailable — falling back to JUNIORBEES as low-vol proxy")

    print(f"  ✓ Nifty 50   : {len(nsei_daily)} days")
    print(f"  ✓ Gold BeES  : {len(gold_daily)} days")

    # ── Resample to monthly returns ────────────────────────────────────────
    def _mret(daily: pd.Series) -> pd.Series:
        return daily.resample("ME").last()[START:END].pct_change()

    nsei_ret   = _mret(nsei_daily)
    gold_ret   = _mret(gold_daily)
    mom_ret    = _mret(mom_daily)
    junior_ret = _mret(junior_daily)
    lowvol_ret = _mret(lowvol_daily)

    vix_monthly: pd.Series | None = None
    if vix_daily is not None:
        vix_monthly = vix_daily.resample("ME").last()[START:END]
        vix_monthly.name = "vix_close"

    # ── NSE PE + Div Yield (month-end archives) ────────────────────────────
    print("\nFetching Nifty PE + Div Yield …")
    pe_dy = fetch_nifty_pe_and_dy(start=START, end=END)

    # ── DXY monthly + Brent daily (loaders — for Spec 03 overlays) ───────────
    print("\nLoading DXY + Brent for overlays …")
    try:
        dxy_monthly_full = loaders.dxy_monthly()
        print(f"  ✓ DXY: {len(dxy_monthly_full)} months, latest={dxy_monthly_full.iloc[-1]:.2f}")
    except Exception as e:
        print(f"  ✗ DXY unavailable ({e}) — DXY overlay inactive")
        dxy_monthly_full = None
    try:
        brent_daily_full = loaders.brent_daily()
        print(f"  ✓ Brent: {len(brent_daily_full)} days, latest=${brent_daily_full.iloc[-1]:.1f}")
    except Exception as e:
        print(f"  ✗ Brent unavailable ({e}) — Brent overlay inactive")
        brent_daily_full = None

    # ── G-Sec yield (loaders) ──────────────────────────────────────────────
    print("\nLoading G-Sec yield …")
    try:
        gsec_series = loaders.india10y()
        print(f"  ✓ G-Sec: {len(gsec_series)} months, latest={gsec_series.iloc[-1]:.2f}%")
    except Exception as e:
        print(f"  ✗ G-Sec failed ({e}) — using 7% constant")
        gsec_series = pd.Series(
            7.0, index=pd.date_range(DAILY_START, END, freq="ME"), name="GSec"
        )

    # ── CPI index levels (FRED) ────────────────────────────────────────────
    print("Fetching CPI from FRED …")
    cpi_series = fetch_cpi_monthly(start="2013-01-01")
    if cpi_series is not None:
        print(f"  ✓ CPI levels: {len(cpi_series)} months")
    else:
        print("  ✗ CPI unavailable — regime will use GDP + Nifty proxy only")

    # Compute monthly inflation rate (for real return calculation)
    if cpi_series is not None:
        inflation = cpi_series.pct_change().dropna()
        inflation.name = "inflation_rate"
    else:
        inflation = pd.Series(
            0.005, index=pd.date_range(START, END, freq="ME"), name="inflation_rate"
        )

    # ── GDP growth (FRED) ─────────────────────────────────────────────────
    print("Fetching India GDP growth from FRED …")
    gdp_series = fetch_gdp_growth(start="2010-01-01")
    if gdp_series is not None:
        print(f"  ✓ GDP growth: {len(gdp_series)} years, latest={gdp_series.iloc[-1]:.2f}%")
    else:
        print("  ✗ GDP unavailable — earnings proxy falls back to Nifty 12m momentum")

    # ── RBI Repo rate (loaders) ────────────────────────────────────────────
    print("Loading RBI Repo rate …")
    try:
        repo_series = loaders.rbi_repo()
        print(f"  ✓ RBI Repo: {len(repo_series)} months, latest={repo_series.iloc[-1]:.2f}%")
    except Exception as e:
        print(f"  ✗ RBI Repo unavailable ({e}) — yield curve signal will be inactive")
        repo_series = None

    # ── Real debt instruments (Fix 1 + Fix 2) ─────────────────────────────
    print("\nLoading debt instruments …")
    liquidbees_m: pd.Series | None = None
    ltgiltbees_m: pd.Series | None = None
    gilt_splice_date: str = "full period (proxy only)"
    try:
        liquidbees_m = loaders.liquidbees_monthly()
        print(f"  ✓ LIQUIDBEES: {len(liquidbees_m)} months, "
              f"first={liquidbees_m.index[0].strftime('%b %Y')}, "
              f"last={liquidbees_m.index[-1].strftime('%b %Y')}")
    except Exception as e:
        print(f"  ✗ LIQUIDBEES unavailable ({e}) — using LIQUID_RET={LIQUID_RET:.4f} constant")
    try:
        ltgiltbees_m = loaders.ltgiltbees_monthly()
        gilt_splice_date = ltgiltbees_m.index[0].strftime("%b %Y")
        print(f"  ✓ LTGILTBEES: {len(ltgiltbees_m)} months, "
              f"first={ltgiltbees_m.index[0].strftime('%b %Y')}, "
              f"last={ltgiltbees_m.index[-1].strftime('%b %Y')}")
        print(f"  ✓ Gilt splice: real LTGILTBEES from {gilt_splice_date}; "
              f"gilt_proxy_return() before that")
    except Exception as e:
        print(f"  ✗ LTGILTBEES unavailable ({e}) — gilt_proxy_return used for all dates")

    # ── Assemble monthly DataFrame ─────────────────────────────────────────
    monthly = pd.concat([nsei_ret, gold_ret, mom_ret, junior_ret, lowvol_ret], axis=1)
    monthly.columns = ["nsei_ret", "gold_ret", "mom_ret", "junior_ret", "lowvol_ret"]
    monthly = monthly.loc[START:END]

    # Gold return cap: clip upside spikes at GOLD_RETURN_CAP, no downside cap
    _gold_uncapped       = monthly["gold_ret"].copy()
    monthly["gold_ret"]  = monthly["gold_ret"].clip(upper=GOLD_RETURN_CAP)
    _gold_cap_mask       = _gold_uncapped > GOLD_RETURN_CAP
    _gold_cap_months     = monthly.index[_gold_cap_mask].tolist()
    _gold_return_removed = float((_gold_uncapped - monthly["gold_ret"]).sum())

    # Fix 1: real LIQUIDBEES returns replace synthetic 0.5%/month constant
    if liquidbees_m is not None:
        lb_ret = liquidbees_m.pct_change().reindex(monthly.index, method="ffill")
        lb_ret.name = "liquid_ret"
        monthly = monthly.join(lb_ret, how="left")
        monthly["liquid_ret"] = monthly["liquid_ret"].ffill().fillna(LIQUID_RET)
    else:
        monthly["liquid_ret"] = LIQUID_RET

    # Fix 2: real LTGILTBEES returns; NaN before splice date → gilt_proxy used in _port_return
    if ltgiltbees_m is not None:
        gb_ret = ltgiltbees_m.pct_change().reindex(monthly.index, method="ffill")
        gb_ret.name = "gilt_ret"
        monthly = monthly.join(gb_ret, how="left")
    else:
        monthly["gilt_ret"] = np.nan

    # Fix 3: pre-LOWVOLIETF fallback — fill NaN lowvol_ret with 60% JUNIORBEES + 40% LIQUIDBEES
    # (before LTGILTBEES started, lowvol_ret is NaN; _port_return fell back to raw Nifty)
    pre_lowvol = monthly["lowvol_ret"].isna()
    if pre_lowvol.any():
        monthly.loc[pre_lowvol, "lowvol_ret"] = (
            0.60 * monthly.loc[pre_lowvol, "junior_ret"]
            + 0.40 * monthly.loc[pre_lowvol, "liquid_ret"]
        )
        n_pre = int(pre_lowvol.sum())
        cutoff = monthly.loc[~pre_lowvol].index[0].strftime("%b %Y") if (~pre_lowvol).any() else "N/A"
        print(f"  ✓ Fix 3: {n_pre} months before {cutoff} use "
              f"60% JUNIORBEES + 40% LIQUIDBEES (was: raw Nifty fallback)")

    if vix_monthly is not None:
        monthly = monthly.join(vix_monthly, how="left")
        monthly["vix_close"] = monthly["vix_close"].ffill()
    else:
        monthly["vix_close"] = np.nan

    # PE + DY — align to month-end index
    pe_dy_aligned = pe_dy.reindex(monthly.index, method="ffill")
    monthly = monthly.join(pe_dy_aligned, how="left")
    monthly[["Nifty_PE", "Div_Yield"]] = monthly[["Nifty_PE", "Div_Yield"]].ffill()

    # G-Sec current month
    gsec_now = gsec_series.reindex(monthly.index, method="ffill")
    gsec_now.name = "GSec_Yield"
    monthly   = monthly.join(gsec_now, how="left")
    monthly["GSec_Yield"] = monthly["GSec_Yield"].ffill().fillna(7.0)

    # RBI Repo rate — forward-fill to cover months past last observation
    if repo_series is not None:
        repo_aligned = repo_series.reindex(monthly.index, method="ffill")
        repo_aligned.name = "RBI_Repo"
        monthly = monthly.join(repo_aligned, how="left")
        monthly["RBI_Repo"] = monthly["RBI_Repo"].ffill()
    else:
        monthly["RBI_Repo"] = np.nan

    # Inflation
    infl_aligned = inflation.reindex(monthly.index, method="ffill").fillna(0.005)
    infl_aligned.name = "inflation_rate"
    monthly = monthly.join(infl_aligned, how="left")

    # Daily slices per month-end (for DMA signal computation)
    monthly["nsei_daily"] = [nsei_daily.loc[:dt] for dt in monthly.index]
    monthly["gold_daily"] = [gold_daily.loc[:dt]  for dt in monthly.index]

    # VIX monthly close series (for z-score signal: resampled from daily cache)
    if vix_daily is not None:
        vix_monthly_full = vix_daily.resample("ME").last()
    else:
        vix_monthly_full = None

    monthly = monthly.dropna(subset=["nsei_ret", "gold_ret", "Nifty_PE"])

    # ── Nifty 50 breadth (Spec 05) ─────────────────────────────────────────
    print("\nLoading Nifty 50 breadth …")
    try:
        breadth_series = load_breadth_monthly()
    except Exception as e:
        print(f"  ✗ Breadth unavailable ({e}) — breadth filter inactive")
        breadth_series = None

    print(f"\n  Monthly dataset: {len(monthly)} rows  ({monthly.index[0].date()} → {monthly.index[-1].date()})")

    return {
        "monthly":          monthly,
        "nsei_daily":       nsei_daily,
        "gold_daily":       gold_daily,
        "cpi_series":       cpi_series,
        "gsec_series":      gsec_series,
        "gdp_series":       gdp_series,
        "pe_series":        pe_dy["Nifty_PE"],
        "dy_series":        pe_dy["Div_Yield"],
        "repo_series":      repo_series,
        "vix_monthly":      vix_monthly_full,
        "dxy_monthly":      dxy_monthly_full,
        "brent_daily":      brent_daily_full,
        "breadth_monthly":  breadth_series,
        "gilt_splice_date":    gilt_splice_date,
        "gold_cap_months":     _gold_cap_months,
        "gold_return_removed": _gold_return_removed,
        "gold_uncapped":       _gold_uncapped,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2 · PORTFOLIO RETURN
# ══════════════════════════════════════════════════════════════════════════════

def _port_return(
    weights:      dict[str, float],
    row:          pd.Series,
    gsec_now:     float,
    gsec_prev:    float | None,
    mom_sig:      int = 0,
    macro_regime: str = "UNKNOWN",
) -> float:
    """Compute one-month portfolio return given weights and asset returns.

    Handles both simple weights {equity, debt, gold} and split weights
    {equity, debt, gold, liquid, gilt} from the upgraded model.
    Gilt return = yield-change duration proxy when NIFTYGILT data unavailable.

    Equity blending logic (FIX 3):
      Bullish (mom_sig >= 0):
        70% MOM100 + 30% JUNIORBEES  (momentum tilt in growth regimes)
      Bearish + REFLATION (mom_sig < 0, REFLATION):
        60% LOWVOLIETF + 40% JUNIORBEES  (defensive equity in inflationary bear)
      Bearish + other regimes (mom_sig < 0, non-REFLATION):
        JUNIORBEES only  (GOLDILOCKS equity weight near 0 anyway from base flip)
    """
    # Equity: three-way conditional blend
    mom_ret    = row.get("mom_ret",    np.nan)
    junior_ret = row.get("junior_ret", np.nan)
    lowvol_ret = row.get("lowvol_ret", np.nan)

    if mom_sig >= 0:
        # Bullish: 70% MOM100 + 30% JUNIORBEES
        if pd.notna(mom_ret) and pd.notna(junior_ret):
            eq_ret = 0.70 * mom_ret + 0.30 * junior_ret
        elif pd.notna(mom_ret):
            eq_ret = mom_ret
        else:
            eq_ret = row["nsei_ret"]
    elif macro_regime == "REFLATION":
        # Bearish REFLATION: 60% LOWVOLIETF + 40% JUNIORBEES
        # Fix 3: pre-LOWVOLIETF (pre-Jun 2018) lowvol_ret is filled with 60/40 blend;
        # the formula below then applies the same weights to that blend — correct.
        if pd.notna(lowvol_ret) and pd.notna(junior_ret):
            eq_ret = 0.60 * lowvol_ret + 0.40 * junior_ret
        elif pd.notna(junior_ret):
            # Fallback when lowvol still NaN (should not occur after Fix 3 fill)
            liq_r = row.get("liquid_ret", LIQUID_RET)
            eq_ret = 0.60 * junior_ret + 0.40 * liq_r
        else:
            eq_ret = row["nsei_ret"]
    else:
        # Bearish other (GOLDILOCKS equity≈0 from base flip, STAGFLATION, DEFLATION):
        # use JUNIORBEES (low-beta safety net)
        eq_ret = junior_ret if pd.notna(junior_ret) else row["nsei_ret"]

    # Fix 1: use real LIQUIDBEES return; Fix 2: use real LTGILTBEES return when available
    liq_r = float(row.get("liquid_ret", LIQUID_RET))
    if pd.isna(liq_r):
        liq_r = LIQUID_RET

    # Debt: check for liquid/gilt sub-weights from upgraded model
    if "liquid" in weights and "gilt" in weights and (weights.get("gilt", 0) > 1e-6):
        # Fix 2: prefer real LTGILTBEES; fall back to duration proxy; then liquid floor
        gilt_etf = row.get("gilt_ret", np.nan)
        if pd.notna(gilt_etf):
            g_ret = float(gilt_etf)
        elif gsec_prev is not None:
            g_ret = gilt_proxy_return(gsec_now, gsec_prev)
        else:
            g_ret = liq_r
        debt_contrib = weights["liquid"] * liq_r + weights["gilt"] * g_ret
    else:
        # Simple model: all debt is liquid
        debt_contrib = weights.get("debt", 0) * liq_r

    gold_contrib  = weights.get("gold", 0) * row["gold_ret"]
    eq_contrib    = weights.get("equity", 0) * eq_ret

    return eq_contrib + debt_contrib + gold_contrib


# ══════════════════════════════════════════════════════════════════════════════
# 3 · BACKTEST ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def _build_simple_signals(
    row:        pd.Series,
    pe_hist:    pd.Series,
) -> TacticalSignals:
    """TacticalSignals for the simple model (PE, ERP, momentum, gold trend)."""
    return TacticalSignals(
        nifty_pe       = float(row["Nifty_PE"]),
        gsec_yield_pct = float(row["GSec_Yield"]),
        nifty_series   = row["nsei_daily"],
        gold_series    = row["gold_daily"],
        pe_history     = pe_hist,
        vix_value      = None,   # simple model doesn't use VIX
    )


def _build_upgraded_signals(
    row:              pd.Series,
    date:             pd.Timestamp,
    pe_hist:          pd.Series,
    dy_series:        pd.Series,
    cpi_series:       pd.Series | None,
    gsec_series:      pd.Series,
    gdp_series:       pd.Series | None,
    vix_monthly:      pd.Series | None = None,
    repo_series:      pd.Series | None = None,
    dxy_monthly:      pd.Series | None = None,
    brent_daily:      pd.Series | None = None,
    breadth_monthly:  pd.Series | None = None,
) -> TacticalSignals:
    """TacticalSignals for the upgraded model (full macro signals)."""
    vix_val = float(row["vix_close"]) if pd.notna(row.get("vix_close")) else None

    # 1-month lag for DY signals
    prev_me  = (date - pd.offsets.MonthEnd(1))
    dy_hist  = dy_series.loc[:prev_me] if len(dy_series.loc[:prev_me]) > 0 else None
    dy_now   = float(dy_series.loc[:prev_me].iloc[-1]) if dy_hist is not None and len(dy_hist) > 0 else None

    # CPI history up to current month (for regime; no lookahead in the level data)
    cpi_hist = cpi_series.loc[:date] if cpi_series is not None else None

    # G-Sec history up to current month
    gsec_hist = gsec_series.loc[:date]

    # VIX monthly history up to current month (for 12m z-score signal)
    vix_hist = vix_monthly.loc[:date] if vix_monthly is not None else None

    # RBI Repo rate — current month (forward-filled from monthly["RBI_Repo"])
    repo_now = float(row["RBI_Repo"]) if pd.notna(row.get("RBI_Repo")) else None

    # DXY monthly up to current month (for DXY overlay z-score)
    dxy_hist = dxy_monthly.loc[:date] if dxy_monthly is not None else None

    # Brent daily up to current month (for 200d SMA overlay)
    brent_hist = brent_daily.loc[:date] if brent_daily is not None else None

    # Breadth — current month-end reading (point-in-time, no lookahead)
    breadth_now: float | None = None
    if breadth_monthly is not None:
        bh = breadth_monthly.loc[:date]
        if len(bh) > 0:
            breadth_now = float(bh.iloc[-1])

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
        gdp_history       = gdp_series,
        vix_history       = vix_hist,
        rbi_repo_pct      = repo_now,
        dxy_monthly       = dxy_hist,
        brent_daily       = brent_hist,
        breadth_pct       = breadth_now,
    )


def _compute_trade_cost(
    cur_weights: dict[str, float],
    target:      dict[str, float],
    port_value:  float,
) -> tuple[float, float]:
    """Full NSE/ETF transaction cost model on a portfolio rebalance.

    Components (Indian market, delivery ETF trades):
      Brokerage  : ₹20 flat per order (one per asset touched, buy or sell)
      STT        : 0.1%  of sell-side turnover
      Exchange   : 0.00345% of total turnover (both sides)
      SEBI levy  : 0.0001% of total turnover
      GST        : 18% on (brokerage + exchange fee)
      Stamp duty : 0.015% of buy-side turnover

    Returns
    -------
    (total_cost_inr, total_turnover_inr)
    """
    buy_val = sell_val = 0.0
    n_orders = 0
    for k in set(list(cur_weights) + list(target)):
        delta = target.get(k, 0.0) - cur_weights.get(k, 0.0)
        if abs(delta) < 1e-4:
            continue
        n_orders += 1
        if delta > 0:
            buy_val  += delta * port_value
        else:
            sell_val += abs(delta) * port_value
    total_to = buy_val + sell_val
    if total_to < 0.01:
        return 0.0, 0.0
    brokerage  = BROKERAGE  * n_orders           # ₹20 × assets touched
    stt        = 0.001      * sell_val            # 0.1%   sell side
    exch_fee   = 0.0000345  * total_to            # 0.00345% both sides
    sebi_fee   = 0.000001   * total_to            # 0.0001%  both sides
    gst        = 0.18       * (brokerage + exch_fee)
    stamp_duty = 0.00015    * buy_val             # 0.015%  buy side
    return brokerage + stt + exch_fee + sebi_fee + gst + stamp_duty, total_to


def _drift_weights(
    weights:       dict[str, float],
    asset_returns: dict[str, float],
) -> dict[str, float]:
    """Update weights to reflect market drift over one month."""
    new_w: dict[str, float] = {}
    total = 0.0
    for k, w in weights.items():
        if k in ("liquid", "gilt"):
            continue   # sub-weights tracked via debt
        grown     = w * (1 + asset_returns.get(k, 0.0))
        new_w[k]  = grown
        total    += grown
    if total == 0:
        return weights
    return {k: v / total for k, v in new_w.items()}


def run_backtest(
    strategy:    str,              # "simple" | "upgraded"
    data:        dict,
    frequency:   str = "monthly",
) -> pd.DataFrame:
    """Run backtest for one strategy and one rebalancing frequency.

    Args:
        strategy:  "simple" or "upgraded"
        data:      dict from build_dataset()
        frequency: "monthly", "quarterly", or "half-yearly"

    Returns:
        DataFrame with columns:
          value, bm_value, real_value, bm_real_value,
          ret, bm_ret, real_ret, bm_real_ret,
          equity_w, debt_w, gold_w,
          rebalanced, macro_regime
    """
    monthly       = data["monthly"]
    pe_full       = data["pe_series"]
    dy_series     = data["dy_series"]
    cpi_series    = data["cpi_series"]
    gsec_full     = data["gsec_series"]
    gdp_series    = data["gdp_series"]
    vix_monthly   = data.get("vix_monthly")
    repo_series   = data.get("repo_series")
    dxy_monthly   = data.get("dxy_monthly")
    brent_daily   = data.get("brent_daily")
    breadth_monthly = data.get("breadth_monthly")

    is_upgraded = (strategy == "upgraded")
    model       = TacticalModel(
        institutional_grade = is_upgraded,
        rebalance_frequency = frequency,
    )

    # Initialise with first month's weights
    first_row    = monthly.iloc[0]
    first_date   = monthly.index[0]
    first_pe_h   = pe_full.loc[:first_date]

    if is_upgraded:
        init_sig = _build_upgraded_signals(
            first_row, first_date, first_pe_h,
            dy_series, cpi_series, gsec_full, gdp_series,
            vix_monthly=vix_monthly, repo_series=repo_series,
            dxy_monthly=dxy_monthly, brent_daily=brent_daily,
            breadth_monthly=breadth_monthly,
        )
    else:
        init_sig = _build_simple_signals(first_row, first_pe_h)

    init_result  = model.allocate(init_sig)
    cur_weights  = {
        "equity": init_result.equity,
        "debt":   init_result.debt,
        "gold":   init_result.gold,
    }

    port_value   = float(CAPITAL)
    bm_value     = float(CAPITAL)
    port_real    = float(CAPITAL)
    bm_real      = float(CAPITAL)

    rebal_count       = 0
    total_cost        = 0.0
    drift_breach_count = 0
    last_rebal        = None
    records: list[dict] = []

    prev_gsec: float | None = None

    for date, row in monthly.iterrows():
        gsec_now = float(row["GSec_Yield"])

        # PE history up to (not including) this month — no lookahead
        pe_hist = pe_full.loc[:date]

        # Build signals & target weights
        if is_upgraded:
            sig = _build_upgraded_signals(
                date=date, row=row, pe_hist=pe_hist,
                dy_series=dy_series, cpi_series=cpi_series,
                gsec_series=gsec_full, gdp_series=gdp_series,
                vix_monthly=vix_monthly, repo_series=repo_series,
                dxy_monthly=dxy_monthly, brent_daily=brent_daily,
                breadth_monthly=breadth_monthly,
            )
        else:
            sig = _build_simple_signals(row=row, pe_hist=pe_hist)

        result  = model.allocate(sig)
        target  = {"equity": result.equity, "debt": result.debt, "gold": result.gold}

        # should_rebalance() handles frequency + drift-breach override
        do_rebal, rebal_reason = model.should_rebalance(
            current_date    = date,
            last_rebal_date = last_rebal,
            current_weights = cur_weights,
            target_weights  = target,
            drift_threshold = DRIFT_BREACH_THRESHOLD,
        )

        trade_cost   = 0.0
        turnover_val = 0.0
        if do_rebal:
            trade_cost, turnover_val = _compute_trade_cost(cur_weights, target, port_value)
            total_cost    += trade_cost
            port_value    -= trade_cost       # deduct cost before period return
            if rebal_reason == "drift_breach":
                drift_breach_count += 1
            cur_weights    = target
            # For upgraded model, also track liquid/gilt split (for return calc)
            if is_upgraded and result.liquid_weight is not None:
                cur_weights["liquid"] = result.liquid_weight
                cur_weights["gilt"]   = result.gilt_weight
            rebal_count    += 1
            last_rebal      = date

        # Extract dual-momentum signal for conditional equity proxy
        mom_sig_val = int(result.signal_breakdown.get("dual_momentum", 0))

        macro_regime = result.macro_regime if is_upgraded else "—"

        # Equity ETF label — reflects blending logic in _port_return()
        if mom_sig_val >= 0:
            equity_etf_label = "70%MOM+30%JNR"
        elif macro_regime == "REFLATION":
            equity_etf_label = "60%LOWVOL+40%JNR"
        else:
            equity_etf_label = "JUNIORBEES"

        # Portfolio return for this month
        port_ret = _port_return(
            cur_weights, row, gsec_now, prev_gsec,
            mom_sig=mom_sig_val, macro_regime=macro_regime,
        )
        bm_ret   = float(row["nsei_ret"])

        monthly_infl  = float(row.get("inflation_rate", 0.005))
        port_real_ret = (1 + port_ret) / (1 + monthly_infl) - 1
        bm_real_ret   = (1 + bm_ret)   / (1 + monthly_infl) - 1

        port_value *= (1 + port_ret)
        bm_value   *= (1 + bm_ret)
        port_real  *= (1 + port_real_ret)
        bm_real    *= (1 + bm_real_ret)

        # Drift weights — match same equity blending as return calculation
        mom_ret    = row.get("mom_ret",    np.nan)
        junior_ret = row.get("junior_ret", np.nan)
        lowvol_ret = row.get("lowvol_ret", np.nan)
        if mom_sig_val >= 0:
            if pd.notna(mom_ret) and pd.notna(junior_ret):
                eq_ret_actual = 0.70 * mom_ret + 0.30 * junior_ret
            elif pd.notna(mom_ret):
                eq_ret_actual = mom_ret
            else:
                eq_ret_actual = row["nsei_ret"]
        elif macro_regime == "REFLATION":
            if pd.notna(lowvol_ret) and pd.notna(junior_ret):
                eq_ret_actual = 0.60 * lowvol_ret + 0.40 * junior_ret
            elif pd.notna(lowvol_ret):
                eq_ret_actual = lowvol_ret
            else:
                eq_ret_actual = row["nsei_ret"]
        else:
            eq_ret_actual = junior_ret if pd.notna(junior_ret) else row["nsei_ret"]

        cur_weights = _drift_weights(
            cur_weights,
            {"equity": eq_ret_actual,
             "debt":   row.get("liquid_ret", LIQUID_RET),
             "gold":   row["gold_ret"]},
        )

        records.append({
            "date":        date,
            "value":       round(port_value, 2),
            "bm_value":    round(bm_value, 2),
            "real_value":  round(port_real, 2),
            "bm_real":     round(bm_real, 2),
            "ret":         round(port_ret,      6),
            "bm_ret":      round(bm_ret,         6),
            "real_ret":    round(port_real_ret,  6),
            "bm_real_ret": round(bm_real_ret,    6),
            "inflation":   round(monthly_infl,   6),
            "equity_w":    round(result.equity,  4),
            "debt_w":      round(result.debt,    4),
            "gold_w":      round(result.gold,    4),
            "liquid_w":    round(result.liquid_weight, 4) if result.liquid_weight is not None else np.nan,
            "gilt_w":      round(result.gilt_weight,   4) if result.gilt_weight   is not None else np.nan,
            "rebalanced":    do_rebal,
            "rebal_reason":  rebal_reason if do_rebal else "",
            "cost_inr":      round(trade_cost,   2),
            "turnover_inr":  round(turnover_val, 2),
            "macro_regime":  macro_regime,
            "dxy_overlay":        result.dxy_overlay_mult   if is_upgraded else np.nan,
            "brent_overlay":      result.brent_overlay_mult if is_upgraded else np.nan,
            "overlay_comb":       result.overlay_combined   if is_upgraded else np.nan,
            "breadth_pct":        result.breadth_pct        if is_upgraded else np.nan,
            "breadth_changed_mom": result.breadth_changed_mom if is_upgraded else False,
            # Report fields
            "signal_score":   result.composite_score,
            "usdinr_mult":    result.signal_breakdown.get("dxy_overlay_mult", np.nan) if is_upgraded else np.nan,
            "vix_z":          result.signal_breakdown.get("vix_zscore",       np.nan) if is_upgraded else np.nan,
            "yc_score":       result.signal_breakdown.get("yield_curve_sig",  np.nan) if is_upgraded else np.nan,
            "equity_etf":     equity_etf_label,
        })

        prev_gsec = gsec_now

    df = pd.DataFrame(records).set_index("date")
    df.attrs["rebal_count"]        = rebal_count
    df.attrs["total_cost"]         = round(total_cost, 2)
    df.attrs["drift_breach_count"] = drift_breach_count
    df.attrs["strategy"]           = strategy
    df.attrs["frequency"]          = frequency

    n_months = len(df)
    print(
        f"  [{strategy:8s} | {frequency:11s}]  "
        f"{n_months} months | {rebal_count} rebalances | "
        f"₹{total_cost:,.0f} costs | "
        f"final ₹{df['value'].iloc[-1]:,.0f}"
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4 · METRICS
# ══════════════════════════════════════════════════════════════════════════════

def _cagr(returns: pd.Series) -> float:
    """CAGR from a monthly return series (annualised)."""
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    years = len(r) / 12
    cumulative = (1 + r).prod()
    return float(cumulative ** (1 / years) - 1)


def _sharpe(returns: pd.Series, rf_monthly: float = RF_MONTHLY) -> float:
    """Annualised Sharpe ratio using monthly excess returns over RF."""
    r = returns.dropna()
    if len(r) < 6:
        return float("nan")
    excess = r - rf_monthly
    return float(excess.mean() / excess.std() * np.sqrt(12))


def _max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative number)."""
    r     = returns.dropna()
    cum   = (1 + r).cumprod()
    peak  = cum.cummax()
    dd    = (cum - peak) / peak
    return float(dd.min())


def _annual_returns(returns: pd.Series) -> dict[int, float]:
    """Compound monthly returns into annual totals."""
    r = returns.dropna()
    result: dict[int, float] = {}
    for year, grp in r.groupby(r.index.year):
        result[year] = float((1 + grp).prod() - 1)
    return result


def compute_metrics(
    results_simple:   pd.DataFrame,
    results_upgraded: pd.DataFrame,
) -> pd.DataFrame:
    """Side-by-side metrics: Simple | Upgraded | Nifty B&H (monthly frequency)."""

    def _m(ret_col: str, real_col: str, df: pd.DataFrame) -> dict:
        r  = df[ret_col].dropna()
        rr = df[real_col].dropna()
        ann = _annual_returns(r)
        best_y  = max(ann.values()) if ann else float("nan")
        worst_y = min(ann.values()) if ann else float("nan")
        return {
            "CAGR (nominal %)":    round(_cagr(r)  * 100, 2),
            "CAGR (real %)":       round(_cagr(rr) * 100, 2),
            "Sharpe (nominal)":    round(_sharpe(r),      3),
            "Max drawdown (%)":    round(_max_drawdown(r) * 100, 2),
            "Best year (%)":       round(best_y  * 100, 2),
            "Worst year (%)":      round(worst_y * 100, 2),
            "Final value (₹)":    f"₹{df['value'].dropna().iloc[-1]:>12,.0f}",
            "Rebalances":          df.attrs.get("rebal_count", "—"),
        }

    def _bm(df: pd.DataFrame) -> dict:
        r  = df["bm_ret"].dropna()
        rr = df["bm_real_ret"].dropna()
        ann = _annual_returns(r)
        return {
            "CAGR (nominal %)":    round(_cagr(r)  * 100, 2),
            "CAGR (real %)":       round(_cagr(rr) * 100, 2),
            "Sharpe (nominal)":    round(_sharpe(r),      3),
            "Max drawdown (%)":    round(_max_drawdown(r) * 100, 2),
            "Best year (%)":       round(max(ann.values()) * 100, 2) if ann else "n/a",
            "Worst year (%)":      round(min(ann.values()) * 100, 2) if ann else "n/a",
            "Final value (₹)":    f"₹{df['bm_value'].dropna().iloc[-1]:>12,.0f}",
            "Rebalances":          "—",
        }

    sm = _m("ret", "real_ret",    results_simple)
    um = _m("ret", "real_ret",    results_upgraded)
    bm = _bm(results_upgraded)

    return pd.DataFrame({
        "Simple Model":      sm,
        "Upgraded Model":    um,
        "Nifty 50 B&H":      bm,
    })


def compute_annual_table(
    results_simple:   pd.DataFrame,
    results_upgraded: pd.DataFrame,
) -> pd.DataFrame:
    """Year-by-year annual returns for all 3 strategies."""
    simple_ann   = _annual_returns(results_simple["ret"].dropna())
    upgraded_ann = _annual_returns(results_upgraded["ret"].dropna())
    bm_ann       = _annual_returns(results_upgraded["bm_ret"].dropna())

    years = sorted(set(simple_ann) | set(upgraded_ann) | set(bm_ann))
    rows = []
    for y in years:
        s = simple_ann.get(y)
        u = upgraded_ann.get(y)
        b = bm_ann.get(y)
        label = str(y) if y < 2026 else "2026 YTD"
        rows.append({
            "Year":          label,
            "Simple (%)":    round(s * 100, 2) if s is not None else "—",
            "Upgraded (%)":  round(u * 100, 2) if u is not None else "—",
            "Nifty B&H (%)": round(b * 100, 2) if b is not None else "—",
            "Model Edge (%)": (
                round((u - b) * 100, 2) if (u is not None and b is not None) else "—"
            ),
        })
    return pd.DataFrame(rows)


def compute_regime_distribution(results_upgraded: pd.DataFrame) -> pd.DataFrame:
    """% of months spent in each macro regime (upgraded model only)."""
    col = results_upgraded["macro_regime"]
    col = col[col != "—"].dropna()
    total = len(col)
    if total == 0:
        return pd.DataFrame()

    counts = col.value_counts()
    order  = ["GOLDILOCKS", "REFLATION", "STAGFLATION", "DEFLATION", "UNKNOWN"]
    rows = []
    for regime in order:
        n = int(counts.get(regime, 0))
        rows.append({
            "Regime":    regime,
            "Months":    n,
            "% of time": f"{n / total * 100:.1f}%",
            "Description": {
                "GOLDILOCKS":  "Growth + falling inflation  (best for equities)",
                "REFLATION":   "Growth + rising inflation   (equities + gold)",
                "STAGFLATION": "Contraction + inflation     (gold, avoid equity)",
                "DEFLATION":   "Contraction + falling CPI   (bonds, safety)",
                "UNKNOWN":     "Insufficient macro data",
            }.get(regime, ""),
        })
    return pd.DataFrame(rows)


def compute_frequency_table(data: dict) -> pd.DataFrame:
    """Run upgraded model at 3 frequencies and compare results."""
    rows = []
    for freq in ("monthly", "quarterly", "half-yearly"):
        df = run_backtest("upgraded", data, frequency=freq)
        r  = df["ret"].dropna()
        rows.append({
            "Frequency":      freq,
            "CAGR (%)":       round(_cagr(r) * 100, 2),
            "Real CAGR (%)":  round(_cagr(df["real_ret"].dropna()) * 100, 2),
            "Sharpe":         round(_sharpe(r), 3),
            "Max DD (%)":     round(_max_drawdown(r) * 100, 2),
            "Rebalances":     df.attrs.get("rebal_count", "—"),
            "Costs (₹)":     f"₹{df.attrs.get('total_cost', 0):,.0f}",
            "Final Value (₹)":f"₹{df['value'].iloc[-1]:,.0f}",
        })
    return pd.DataFrame(rows).set_index("Frequency")


# ══════════════════════════════════════════════════════════════════════════════
# 5 · PRINT OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def print_metrics_table(metrics: pd.DataFrame) -> None:
    sep = "═" * 72
    print(f"\n{sep}")
    print("  SIDE-BY-SIDE METRICS  (monthly rebalancing, Jan 2015 – Mar 2026)")
    print(sep)
    hdr = f"  {'Metric':<26}  {'Simple Model':>14}  {'Upgraded Model':>14}  {'Nifty B&H':>12}"
    print(hdr)
    print("─" * 72)
    for metric, row in metrics.iterrows():
        s = row["Simple Model"]
        u = row["Upgraded Model"]
        b = row["Nifty 50 B&H"]
        fmt = lambda v: (
            f"{v:>14.2f}" if isinstance(v, float) else
            f"{v:>14.3f}" if isinstance(v, (int,)) else
            f"{str(v):>14}"
        )
        print(f"  {metric:<26}  {fmt(s)}  {fmt(u)}  {str(b):>12}")
    print(sep)


def print_annual_table(annual: pd.DataFrame) -> None:
    sep = "═" * 68
    print(f"\n{sep}")
    print("  YEAR-BY-YEAR RETURNS  (monthly rebalancing)")
    print(sep)
    print(
        f"  {'Year':<10}  {'Simple (%)':>10}  {'Upgraded (%)':>12}  "
        f"{'Nifty B&H (%)':>13}  {'Model Edge':>10}"
    )
    print("─" * 68)
    for _, row in annual.iterrows():
        yr   = str(row["Year"])
        s    = row["Simple (%)"]
        u    = row["Upgraded (%)"]
        b    = row["Nifty B&H (%)"]
        edge = row["Model Edge (%)"]

        fmt_ret = lambda v: f"{v:>10.2f}" if isinstance(v, float) else f"{'—':>10}"
        edge_s  = f"{edge:>10.2f}" if isinstance(edge, float) else f"{'—':>10}"
        # Mark edge years
        mark = " ✓" if isinstance(edge, float) and edge > 0 else ("  ✗" if isinstance(edge, float) else "")
        print(
            f"  {yr:<10}  {fmt_ret(s)}  {fmt_ret(u):>12}  {fmt_ret(b):>13}  {edge_s}{mark}"
        )
    print(sep)


def print_regime_table(regime_df: pd.DataFrame) -> None:
    if regime_df.empty:
        return
    sep = "═" * 72
    print(f"\n{sep}")
    print("  MACRO REGIME DISTRIBUTION  (upgraded model, monthly frequency)")
    print(sep)
    for _, row in regime_df.iterrows():
        print(
            f"  {row['Regime']:<14}  {row['% of time']:>7}  "
            f"({row['Months']:>3} months)   {row['Description']}"
        )
    print(sep)


def _print_cost_breakdown(df: pd.DataFrame) -> None:
    """Part B — per-rebalance cost validation table."""
    rebals = df[df["rebalanced"]].copy()
    sep = "─" * 78
    print(f"\n  {'Date':<12} {'Turnover ₹':>12} {'Cost ₹':>9} {'Cost %':>8} {'Reason':<14}")
    print(f"  {sep}")
    for date, row in rebals.iterrows():
        pct = row["cost_inr"] / row["value"] * 100 if row["value"] > 0 else 0
        reason = row.get("rebal_reason", "scheduled")
        print(f"  {date.strftime('%b %Y'):<12} "
              f"{row['turnover_inr']:>12,.0f} "
              f"{row['cost_inr']:>9,.2f} "
              f"{pct:>7.3f}% "
              f"{reason:<14}")
    print(f"  {sep}")
    total_cost = df["cost_inr"].sum()
    avg_cost   = total_cost / len(rebals) if len(rebals) > 0 else 0
    print(f"  Total cost paid        : ₹{total_cost:,.2f}")
    print(f"  Cost as % starting cap : {total_cost / CAPITAL * 100:.2f}%")
    print(f"  Avg cost per rebalance : ₹{avg_cost:,.2f}")
    print(f"  Rebalances printed     : {len(rebals)}")


def _print_enhanced_freq_table(
    freq_results: dict[str, pd.DataFrame],
) -> str:
    """Part C — enhanced frequency comparison. Returns winning frequency name."""
    sep = "═" * 76
    print(f"\n{sep}")
    print("  FREQUENCY COMPARISON — WITH FULL COST MODEL")
    print(sep)

    rows = []
    for freq, df in freq_results.items():
        r      = df["ret"].dropna()
        cagr   = _cagr(r) * 100
        sharpe = _sharpe(r)
        maxdd  = _max_drawdown(r) * 100
        calmar = round(cagr / abs(maxdd), 2) if maxdd != 0 else float("nan")
        n_reb  = df.attrs.get("rebal_count", 0)
        tot_c  = df.attrs.get("total_cost", 0.0)
        drifts = df.attrs.get("drift_breach_count", 0)
        ann    = _annual_returns(r)
        best_y = max(ann, key=ann.get)
        worst_y = min(ann, key=ann.get)
        rows.append({
            "freq":       freq,
            "CAGR":       round(cagr,   2),
            "Sharpe":     round(sharpe, 3),
            "MaxDD":      round(maxdd,  2),
            "Calmar":     calmar,
            "TotalCost":  tot_c,
            "CostPct":    round(tot_c / CAPITAL * 100, 2),
            "Rebals":     n_reb,
            "AvgCost":    round(tot_c / n_reb, 2) if n_reb > 0 else 0.0,
            "Drifts":     drifts,
            "BestY":      best_y,
            "BestYRet":   round(ann[best_y] * 100, 1),
            "WorstY":     worst_y,
            "WorstYRet":  round(ann[worst_y] * 100, 1),
            "Final":      df["value"].iloc[-1],
        })

    hdr = (f"  {'Metric':<20} {'Monthly':>12} {'Quarterly':>12} {'Half-yearly':>12}")
    print(hdr)
    print(f"  {'─'*58}")
    metrics = [
        ("CAGR (%)",          "CAGR",     "{:.2f}%"),
        ("Sharpe",            "Sharpe",   "{:.3f}"),
        ("Max DD (%)",        "MaxDD",    "{:.2f}%"),
        ("Calmar",            "Calmar",   "{:.2f}"),
        ("Total cost ₹",      "TotalCost","₹{:,.0f}"),
        ("Cost % capital",    "CostPct",  "{:.2f}%"),
        ("Num rebalances",    "Rebals",   "{:d}"),
        ("Avg cost/rebal ₹",  "AvgCost",  "₹{:,.0f}"),
        ("Drift breaches",    "Drifts",   "{:d}"),
        ("Best year",         "BestY",    "{}"),
        ("Best year ret",     "BestYRet", "{:.1f}%"),
        ("Worst year",        "WorstY",   "{}"),
        ("Worst year ret",    "WorstYRet","{:.1f}%"),
        ("Final value ₹",     "Final",    "₹{:,.0f}"),
    ]
    for label, key, fmt in metrics:
        vals = [fmt.format(row[key]) for row in rows]
        print(f"  {label:<20} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")
    print(sep)

    winner = max(rows, key=lambda x: x["Calmar"])
    print(f"\n  Winner (highest Calmar): {winner['freq'].upper()} "
          f"— Calmar {winner['Calmar']:.2f}")
    return winner["freq"]


def _print_anomaly_check(df: pd.DataFrame, freq_name: str) -> None:
    """Part D — annual returns table + monthly distribution for a backtest result."""
    sep = "═" * 76
    r   = df["ret"].dropna()

    # ── Annual returns table ───────────────────────────────────────────────────
    print(f"\n{sep}")
    print(f"  ANOMALY CHECK — {freq_name.upper()} FREQUENCY")
    print(sep)
    print(f"  {'Year':<6} {'Portfolio%':>11} {'Nifty%':>8} {'Regime':>12} "
          f"{'Rebals':>7} {'Cost ₹':>9}")
    print(f"  {'─'*62}")

    for year in sorted(df.index.year.unique()):
        yr_df    = df[df.index.year == year]
        yr_ret   = float((1 + yr_df["ret"].dropna()).prod() - 1) * 100
        yr_bm    = float((1 + yr_df["bm_ret"].dropna()).prod() - 1) * 100
        yr_reb   = int(yr_df["rebalanced"].sum())
        yr_cost  = float(yr_df["cost_inr"].sum())
        # dominant regime
        regime_counts = yr_df["macro_regime"].value_counts()
        dom_regime = regime_counts.index[0] if len(regime_counts) else "—"
        label = f"{year}" if year < 2026 else "2026 YTD"
        edge  = "✓" if yr_ret > yr_bm else "✗"
        print(f"  {label:<6} {yr_ret:>10.2f}% {yr_bm:>7.2f}%  "
              f"{dom_regime:>12}  {yr_reb:>6}  {yr_cost:>9,.0f}")
    print(f"  {'─'*62}")

    # ── Monthly distribution ───────────────────────────────────────────────────
    best_idx  = r.idxmax()
    worst_idx = r.idxmin()
    best_reg  = df.loc[best_idx, "macro_regime"] if "macro_regime" in df.columns else "—"
    worst_reg = df.loc[worst_idx, "macro_regime"] if "macro_regime" in df.columns else "—"

    print(f"\n  Monthly return distribution:")
    print(f"  {'─'*60}")
    print(f"  Best month   : {r.max()*100:+.2f}%  "
          f"({best_idx.strftime('%b %Y')}, {best_reg})")
    print(f"  Worst month  : {r.min()*100:+.2f}%  "
          f"({worst_idx.strftime('%b %Y')}, {worst_reg})")
    print(f"  Months > +5% : {int((r > 0.05).sum())}")
    print(f"  Months < -5% : {int((r < -0.05).sum())}")
    print(f"  Months +ve   : {int((r > 0).sum())} / {len(r)}")
    print(f"  Avg monthly  : {r.mean()*100:+.2f}%")
    print(f"  Std dev      : {r.std()*100:.2f}%")
    print(sep)


def generate_monthly_csv(
    df:             pd.DataFrame,
    gold_uncapped:  pd.Series,
    output_path:    Path,
) -> None:
    """Save v2_monthly_allocation_returns.csv — one row per month 2015–2026.

    Columns: Date | Regime | Equity% | Gold% | Debt% | Equity_ETF |
             Signal_Score | USDINR_Mult | VIX_Z | YC_Score |
             Portfolio_Return% | Nifty_Return% | Gold_Return%_Raw |
             Rebalance_Trigger | Transaction_Cost_INR |
             Cumulative_Return% | Cumulative_Nifty%
    """
    out = pd.DataFrame(index=df.index)

    out["Regime"]         = df["macro_regime"]
    out["Equity%"]        = (df["equity_w"] * 100).round(2)
    out["Gold%"]          = (df["gold_w"]   * 100).round(2)
    out["Debt%"]          = (df["debt_w"]   * 100).round(2)
    out["Equity_ETF"]     = df["equity_etf"] if "equity_etf" in df.columns else ""

    out["Signal_Score"]   = df["signal_score"] if "signal_score" in df.columns else np.nan
    out["USDINR_Mult"]    = df["usdinr_mult"].round(3)  if "usdinr_mult"  in df.columns else np.nan
    out["VIX_Z"]          = df["vix_z"].round(3)        if "vix_z"        in df.columns else np.nan
    out["YC_Score"]       = df["yc_score"]              if "yc_score"     in df.columns else np.nan

    out["Portfolio_Return%"] = (df["ret"] * 100).round(4)
    out["Nifty_Return%"]     = (df["bm_ret"] * 100).round(4)

    # Raw uncapped gold return aligned to backtest index
    gold_raw = gold_uncapped.reindex(df.index)
    out["Gold_Return%_Raw"] = (gold_raw * 100).round(4)

    out["Rebalance_Trigger"]     = df["rebal_reason"].where(df["rebalanced"], "")
    out["Transaction_Cost_INR"]  = df["cost_inr"].round(2)

    # Cumulative returns (base = 100%)
    cum_port  = (1 + df["ret"].fillna(0)).cumprod() - 1
    cum_nifty = (1 + df["bm_ret"].fillna(0)).cumprod() - 1
    out["Cumulative_Return%"] = (cum_port  * 100).round(4)
    out["Cumulative_Nifty%"]  = (cum_nifty * 100).round(4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.index.name = "Date"
    out.to_csv(output_path)
    print(f"  ✓ Monthly CSV saved → {output_path}  ({len(out)} rows)")


def generate_annual_csv(
    df:          pd.DataFrame,
    output_path: Path,
) -> None:
    """Save v2_annual_summary.csv — one row per calendar year.

    Columns: Year | Portfolio_CAGR% | Nifty_Return% | Alpha_pp |
             Dominant_Regime | Months_USDINR_Fired | Months_VIX_Fired |
             Total_Cost_INR | Best_Month | Worst_Month
    """
    rows = []
    for year in sorted(df.index.year.unique()):
        yr = df[df.index.year == year]

        port_ret = float((1 + yr["ret"].dropna()).prod() - 1) * 100
        bm_ret   = float((1 + yr["bm_ret"].dropna()).prod() - 1) * 100
        alpha    = round(port_ret - bm_ret, 2)

        regime_counts = yr["macro_regime"].value_counts()
        dominant = regime_counts.index[0] if len(regime_counts) else "—"

        # USDINR overlay fired = usdinr_mult < 1.0 (equity was reduced)
        n_usdinr = 0
        if "usdinr_mult" in yr.columns:
            n_usdinr = int((yr["usdinr_mult"].dropna() < 1.0).sum())

        # VIX signal fired = |vix_z| triggered a score (z>1.5 fear or z<-0.5 low)
        n_vix = 0
        if "vix_z" in yr.columns:
            vz = yr["vix_z"].dropna()
            n_vix = int(((vz > 1.5) | (vz < -0.5)).sum())

        total_cost = float(yr["cost_inr"].sum())

        best_idx  = yr["ret"].idxmax()
        worst_idx = yr["ret"].idxmin()
        best_m    = f"{best_idx.strftime('%b %Y')} ({yr['ret'].loc[best_idx]*100:+.2f}%)"
        worst_m   = f"{worst_idx.strftime('%b %Y')} ({yr['ret'].loc[worst_idx]*100:+.2f}%)"

        label = f"{year}" if year < 2026 else "2026 YTD"
        rows.append({
            "Year":                 label,
            "Portfolio_CAGR%":      round(port_ret, 2),
            "Nifty_Return%":        round(bm_ret,   2),
            "Alpha_pp":             alpha,
            "Dominant_Regime":      dominant,
            "Months_USDINR_Fired":  n_usdinr,
            "Months_VIX_Fired":     n_vix,
            "Total_Cost_INR":       round(total_cost, 2),
            "Best_Month":           best_m,
            "Worst_Month":          worst_m,
        })

    annual_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annual_df.to_csv(output_path, index=False)
    print(f"  ✓ Annual CSV saved  → {output_path}  ({len(annual_df)} rows)")


def print_frequency_table(freq_df: pd.DataFrame) -> None:
    sep = "═" * 80
    print(f"\n{sep}")
    print("  FREQUENCY COMPARISON  (upgraded model)")
    print(sep)
    print(
        f"  {'Frequency':<14}  {'CAGR (%)':>8}  {'Real%':>6}  "
        f"{'Sharpe':>7}  {'MaxDD%':>7}  {'Rebals':>7}  {'Costs':>9}  {'Final ₹':>16}"
    )
    print("─" * 80)
    for freq, row in freq_df.iterrows():
        print(
            f"  {freq:<14}  {row['CAGR (%)']:>8.2f}  {row['Real CAGR (%)']:>6.2f}  "
            f"{row['Sharpe']:>7.3f}  {row['Max DD (%)']:>7.2f}  {row['Rebalances']:>7}  "
            f"{row['Costs (₹)']:>9}  {row['Final Value (₹)']:>16}"
        )
    print(sep)


# ══════════════════════════════════════════════════════════════════════════════
# 6 · INTERACTIVE HTML CHART
# ══════════════════════════════════════════════════════════════════════════════

def plot_full_comparison(
    results_simple:   pd.DataFrame,
    results_upgraded: pd.DataFrame,
    annual:           pd.DataFrame,
    output_path:      Path,
) -> None:
    """Generate and save the full comparison HTML chart."""

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.45, 0.30, 0.25],
        subplot_titles=[
            "Portfolio Value — Nominal (₹)",
            "Portfolio Value — Real Inflation-Adjusted (₹ Jan 2015)",
            "Annual Returns (%)",
        ],
        vertical_spacing=0.08,
    )

    # ── Panel 1: Nominal equity curves (3 strategies) ─────────────────────
    fig.add_trace(go.Scatter(
        x=results_upgraded.index, y=results_upgraded["value"],
        name="Upgraded Tactical",
        line=dict(color="#1a6faf", width=2.5),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=results_simple.index, y=results_simple["value"],
        name="Simple Tactical",
        line=dict(color="#2ca02c", width=1.8, dash="dot"),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=results_upgraded.index, y=results_upgraded["bm_value"],
        name="Nifty 50 B&H",
        line=dict(color="#d62728", width=1.8, dash="dash"),
    ), row=1, col=1)

    # Regime shading on panel 1 from upgraded model's macro_regime
    _add_regime_shading(fig, results_upgraded, row=1)

    # ── Panel 2: Real equity curves ────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=results_upgraded.index, y=results_upgraded["real_value"],
        name="Upgraded (Real ₹)",
        line=dict(color="#1a6faf", width=2.0, dash="dot"),
        showlegend=True,
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=results_upgraded.index, y=results_upgraded["bm_real"],
        name="Nifty B&H (Real ₹)",
        line=dict(color="#d62728", width=1.8, dash="dot"),
        showlegend=True,
    ), row=2, col=1)

    # ── Panel 3: Annual return grouped bar chart ────────────────────────────
    full_years = annual[annual["Year"].apply(lambda y: str(y).isdigit() and int(y) < 2026)]

    for col, color, name in [
        ("Upgraded (%)", "#1a6faf", "Upgraded"),
        ("Simple (%)",   "#2ca02c", "Simple"),
        ("Nifty B&H (%)", "#d62728", "Nifty B&H"),
    ]:
        vals = [v if isinstance(v, float) else None for v in full_years[col].tolist()]
        fig.add_trace(go.Bar(
            x=full_years["Year"].astype(str).tolist(),
            y=vals,
            name=name,
            marker_color=color,
            opacity=0.8,
        ), row=3, col=1)

    # Zero line on returns chart
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=0.8, row=3, col=1)

    # ── Legend for macro regime shading ───────────────────────────────────
    for regime, color in REGIME_COLORS.items():
        if regime == "UNKNOWN":
            continue
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(size=10, color=color.replace("0.10", "0.6"), symbol="square"),
            name=f"Regime: {regime}",
            showlegend=True,
        ), row=1, col=1)

    fig.update_layout(
        title=dict(
            text="Tactical Allocation vs Nifty 50 — Full 10-Year Backtest (Jan 2015 – Mar 2026)",
            font=dict(size=18),
        ),
        hovermode="x unified",
        legend=dict(orientation="v", x=1.01, y=0.99, xanchor="left"),
        height=1050,
        template="plotly_white",
        barmode="group",
    )
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f", row=2, col=1)
    fig.update_yaxes(ticksuffix="%", row=3, col=1)
    fig.update_xaxes(showgrid=True, row=3, col=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path))
    print(f"\n  Chart saved → {output_path}")


def _add_regime_shading(fig: go.Figure, results: pd.DataFrame, row: int) -> None:
    """Add coloured vertical bands for each macro regime period."""
    prev_regime: str | None = None
    prev_date:   pd.Timestamp | None = None

    for date, res_row in results.iterrows():
        regime = str(res_row.get("macro_regime", "UNKNOWN"))
        if regime != prev_regime and prev_regime is not None and prev_date is not None:
            color = REGIME_COLORS.get(prev_regime, "rgba(0,0,0,0)")
            fig.add_vrect(
                x0=prev_date, x1=date,
                fillcolor=color, layer="below", line_width=0,
                row=row, col=1,
            )
        prev_regime = regime
        prev_date   = date


# ══════════════════════════════════════════════════════════════════════════════
# 7 · MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    overall_sep = "═" * 72

    print(f"\n{overall_sep}")
    print("  QUANT-LAB · FULL 10-YEAR BACKTEST COMPARISON")
    print(f"  Period  : Jan 2015 → Mar 2026")
    print(f"  Capital : ₹{CAPITAL:,.0f}  (₹10 lakh)")
    print(f"  Strategies: Simple model | Upgraded model | Nifty 50 B&H")
    print(f"  Frequencies: Monthly | Quarterly | Half-yearly")
    print(overall_sep)

    # ── 1. Fetch all data (once, shared across all runs) ─────────────────────
    data = build_dataset()
    gilt_splice_date    = data.get("gilt_splice_date", "full period (proxy only)")
    gold_cap_months     = data.get("gold_cap_months", [])
    gold_return_removed = data.get("gold_return_removed", 0.0)

    # ── 2. Primary comparison: monthly frequency ──────────────────────────────
    print(f"\n{overall_sep}")
    print("  RUNNING BACKTESTS (monthly frequency — primary comparison)")
    print(overall_sep)
    results_simple   = run_backtest("simple",   data, frequency="monthly")
    results_upgraded = run_backtest("upgraded", data, frequency="monthly")

    # ── 3. Compute all metrics ────────────────────────────────────────────────
    metrics = compute_metrics(results_simple, results_upgraded)
    annual  = compute_annual_table(results_simple, results_upgraded)
    regime  = compute_regime_distribution(results_upgraded)

    # ── 4. Frequency comparison (upgraded model) ──────────────────────────────
    print(f"\n{overall_sep}")
    print("  RUNNING FREQUENCY COMPARISON (upgraded model)")
    print(overall_sep)
    # Monthly already done; run quarterly and half-yearly
    results_quarterly   = run_backtest("upgraded", data, frequency="quarterly")
    results_halfyearly  = run_backtest("upgraded", data, frequency="half-yearly")

    r_m  = results_upgraded["ret"].dropna()
    r_q  = results_quarterly["ret"].dropna()
    r_hy = results_halfyearly["ret"].dropna()

    freq_rows = []
    for label, df, r in [
        ("monthly",     results_upgraded,   r_m),
        ("quarterly",   results_quarterly,  r_q),
        ("half-yearly", results_halfyearly, r_hy),
    ]:
        freq_rows.append({
            "Frequency":       label,
            "CAGR (%)":        round(_cagr(r) * 100, 2),
            "Real CAGR (%)":   round(_cagr(df["real_ret"].dropna()) * 100, 2),
            "Sharpe":          round(_sharpe(r), 3),
            "Max DD (%)":      round(_max_drawdown(r) * 100, 2),
            "Rebalances":      df.attrs.get("rebal_count", "—"),
            "Costs (₹)":      f"₹{df.attrs.get('total_cost', 0):,.0f}",
            "Final Value (₹)": f"₹{df['value'].iloc[-1]:,.0f}",
        })
    freq_df = pd.DataFrame(freq_rows).set_index("Frequency")
    freq_results = {
        "monthly":     results_upgraded,
        "quarterly":   results_quarterly,
        "half-yearly": results_halfyearly,
    }

    # ── 5. Print all tables ───────────────────────────────────────────────────
    print_metrics_table(metrics)
    print_annual_table(annual)
    print_regime_table(regime)
    print_frequency_table(freq_df)

    # ── Part B: cost model validation (monthly run) ───────────────────────────
    print(f"\n{overall_sep}")
    print("  PART B — COST MODEL VALIDATION  (monthly, per rebalance)")
    print(overall_sep)
    _print_cost_breakdown(results_upgraded)

    # ── Part C: enhanced frequency comparison ─────────────────────────────────
    winner_freq = _print_enhanced_freq_table(freq_results)

    # ── Part D: anomaly check for winning frequency ───────────────────────────
    winner_df = freq_results[winner_freq]
    _print_anomaly_check(winner_df, winner_freq)

    # ── 6. Chart & CSV ────────────────────────────────────────────────────────
    chart_path = REPORTS_DIR / "pdf" / "full_backtest_comparison.html"
    plot_full_comparison(results_simple, results_upgraded, annual, chart_path)

    csv_path = REPORTS_DIR / "csv" / "full_backtest_monthly.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    export_cols = [
        "value", "bm_value", "real_value", "bm_real",
        "ret", "bm_ret", "real_ret", "bm_real_ret",
        "equity_w", "debt_w", "gold_w",
        "rebalanced", "macro_regime",
    ]
    results_upgraded[export_cols].to_csv(csv_path, index_label="date")
    print(f"  CSV saved   → {csv_path}")

    # ── Detailed monthly + annual CSV reports ─────────────────────────────────
    gold_uncapped = data.get("gold_uncapped", pd.Series(dtype=float))
    generate_monthly_csv(
        results_upgraded,
        gold_uncapped,
        REPORTS_DIR / "csv" / "v2_monthly_allocation_returns.csv",
    )
    generate_annual_csv(
        results_upgraded,
        REPORTS_DIR / "csv" / "v2_annual_summary.csv",
    )

    # ── 7. Final summary ──────────────────────────────────────────────────────
    V1_BASELINE   = {"CAGR": 22.39, "Sharpe": 1.616, "MaxDD": -8.32, "Calmar": 2.69}
    V2_SIGNALS    = {"CAGR": 22.39, "Sharpe": 1.616, "MaxDD": -8.32, "Calmar": 2.69}
    V2_OVERLAYS   = {"CAGR": 22.07, "Sharpe": 1.640, "MaxDD": -7.86, "Calmar": 2.81}
    V2_BASELINE   = V1_BASELINE   # alias for existing code below
    # Spec 09 historical anchors: pre-debt-fix numbers
    V1_ORIGINAL   = {"CAGR": 23.14, "Sharpe": 1.494, "MaxDD": -8.73, "Calmar": 2.65}
    V2_PRE_FIX    = {"CAGR": 23.49, "Sharpe": 1.658, "MaxDD": -6.05, "Calmar": 3.88}

    u_ret  = r_m
    u_cagr = round(_cagr(u_ret) * 100, 2)
    u_shr  = round(_sharpe(u_ret), 3)
    u_dd   = round(_max_drawdown(u_ret) * 100, 2)
    u_cal  = round(u_cagr / abs(u_dd), 2) if u_dd != 0 else float("nan")
    b_cagr = round(_cagr(results_upgraded["bm_ret"].dropna()) * 100, 2)
    u_final = results_upgraded["value"].iloc[-1]
    b_final = results_upgraded["bm_value"].iloc[-1]

    # Overlay firing counts (REFLATION months only)
    ov = results_upgraded[results_upgraded["macro_regime"] == "REFLATION"]
    n_reflation  = len(ov)
    n_dxy        = int((ov["dxy_overlay"].dropna()   < 1.0).sum())
    n_brent      = int((ov["brent_overlay"].dropna() < 1.0).sum())
    n_both       = int(((ov["dxy_overlay"].dropna() < 1.0) & (ov["brent_overlay"].dropna() < 1.0)).sum())
    pct_combined = round((n_dxy + n_brent - n_both) / n_reflation * 100, 1) if n_reflation > 0 else 0.0

    sep = "─" * 72
    # Breadth sensitivity
    n_breadth_changed = int(results_upgraded["breadth_changed_mom"].sum()) if "breadth_changed_mom" in results_upgraded.columns else 0
    n_total_months    = len(results_upgraded)
    pct_breadth       = n_breadth_changed / n_total_months * 100 if n_total_months > 0 else 0.0
    if pct_breadth < 5:
        breadth_flag = "  ⚠ BREADTH TOO TIGHT — fires in <5% of months, widen thresholds"
    elif pct_breadth > 25:
        breadth_flag = "  ⚠ BREADTH TOO LOOSE — fires in >25% of months, tighten thresholds"
    else:
        breadth_flag = "  ✓ Breadth sensitivity within 5–25% target range"

    print(f"\n{overall_sep}")
    print("  SPEC 05 VALIDATION — 4-column comparison")
    print(overall_sep)
    print(f"  {'Metric':<8}  {'v1 baseline':>12}  {'+ signals':>12}  {'+ overlays':>12}  {'+ breadth':>12}")
    print(f"  {'─'*64}")
    for key, fmt in [("CAGR", "{:.2f}%"), ("Sharpe", "{:.3f}"),
                     ("MaxDD", "{:.2f}%"), ("Calmar", "{:.2f}")]:
        v1  = V1_BASELINE[key]
        v2s = V2_SIGNALS[key]
        v2o = V2_OVERLAYS[key]
        v_cur = {"CAGR": u_cagr, "Sharpe": u_shr, "MaxDD": u_dd, "Calmar": u_cal}[key]
        print(f"  {key:<8}  {fmt.format(v1):>12}  {fmt.format(v2s):>12}  "
              f"{fmt.format(v2o):>12}  {fmt.format(v_cur):>12}")
    print(overall_sep)
    print(f"\n  BREADTH SENSITIVITY  (total months = {n_total_months})")
    print(f"  {'─'*50}")
    print(f"  Months breadth changed momentum score : {n_breadth_changed}  ({pct_breadth:.1f}%)")
    print(breadth_flag)
    print(f"\n  OVERLAY FIRING COUNTS  (REFLATION months = {n_reflation})")
    print(f"  {'─'*50}")
    print(f"  DXY overlay fired       : {n_dxy:>3} months  ({n_dxy/n_reflation*100:.1f}% of REFLATION)")
    print(f"  Any overlay fired       : {n_dxy:>3} months  ({pct_combined:.1f}% of REFLATION)")
    flag = "  ⚠ OVERLAYS TOO SENSITIVE — thresholds need review" if pct_combined > 30 else "  ✓ Within 30% sensitivity threshold"
    print(flag)
    print(overall_sep)
    print(f"\n  Upgraded model CAGR   : {u_cagr:.2f}%")
    print(f"  Nifty B&H CAGR        : {b_cagr:.2f}%")
    print(f"  Alpha (upgraded - BH) : {u_cagr - b_cagr:+.2f}pp p.a.")
    print(f"  Upgraded final value  : ₹{u_final:,.0f}")
    print(f"  Benchmark final value : ₹{b_final:,.0f}")
    print(f"  Wealth ratio          : {u_final / b_final:.2f}x  (upgraded vs B&H)")
    print(overall_sep)

    # ── Gold return cap summary ────────────────────────────────────────────────
    UNCAPPED = {"CAGR": 23.11, "Sharpe": 1.626, "MaxDD": -6.08, "Calmar": 3.80}
    print(f"\n{overall_sep}")
    print(f"  GOLD RETURN CAP  (≤ {GOLD_RETURN_CAP*100:.0f}%/month, upside only)")
    print(overall_sep)
    print(f"  Cap applied in {len(gold_cap_months)} month(s):")
    for d in gold_cap_months:
        print(f"    {d.strftime('%b %Y')}")
    print(f"  Total return removed by capping: {gold_return_removed*100:.2f}pp")
    print(f"\n  {'Metric':<10} {'uncapped':>12} {'capped at 8%':>14}")
    print(f"  {'─'*40}")
    cur_cap = {"CAGR": u_cagr, "Sharpe": u_shr, "MaxDD": u_dd, "Calmar": u_cal}
    for key, fmt in [("CAGR", "{:.2f}%"), ("Sharpe", "{:.3f}"),
                     ("MaxDD", "{:.2f}%"), ("Calmar", "{:.2f}")]:
        print(f"  {key:<10} {fmt.format(UNCAPPED[key]):>12} {fmt.format(cur_cap[key]):>14}")
    print(overall_sep)

    # ── Debt-instrument fix comparison (v1 original | v2 pre-fix | v2 post-fix) ──
    print(f"\n{overall_sep}")
    print("  DEBT INSTRUMENT FIX — BEFORE / AFTER")
    print(f"  Fix 1: LIQUID_RET constant → real LIQUIDBEES.NS returns")
    print(f"  Fix 2: gilt_proxy_return() → real LTGILTBEES.NS (splice: {gilt_splice_date})")
    print(f"  Fix 3: pre-LOWVOLIETF Nifty fallback → 60% JUNIORBEES + 40% LIQUIDBEES")
    print(overall_sep)
    print(f"  {'Metric':<8}  {'v1 original':>12}  {'v2 pre-fix':>12}  {'v2 post-fix':>12}")
    print(f"  {'─'*50}")
    cur = {"CAGR": u_cagr, "Sharpe": u_shr, "MaxDD": u_dd, "Calmar": u_cal}
    for key, fmt in [("CAGR", "{:.2f}%"), ("Sharpe", "{:.3f}"),
                     ("MaxDD", "{:.2f}%"), ("Calmar", "{:.2f}")]:
        print(f"  {key:<8}  {fmt.format(V1_ORIGINAL[key]):>12}  "
              f"{fmt.format(V2_PRE_FIX[key]):>12}  {fmt.format(cur[key]):>12}")
    print(overall_sep)
    print("\nDone.\n")
