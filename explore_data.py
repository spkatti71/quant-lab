"""
explore_data.py
===============
Pull all candidate data series, compute stats and correlations,
print a structured report. No model changes. No backtest.

Run:  python explore_data.py
Deps: pip install yfinance pandas_datareader pandas numpy pyarrow
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.resolve()
RAW_DIR   = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = BASE_DIR / "data" / "explore_report.json"

START = "2014-01-01"
END   = "2026-03-31"

report: dict = {}   # accumulates all numerical results


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def hint(msg: str) -> None:
    print(f"\nDesign hint: {msg}\n")


def load_or_fetch_yf(name: str, ticker: str) -> pd.Series:
    """Return daily Adj Close (or Close) cached as Parquet."""
    path = RAW_DIR / f"{name}.parquet"
    if path.exists():
        s = pd.read_parquet(path).squeeze()
        print(f"  [cache] {name}")
        return s
    print(f"  [fetch] {name} ({ticker}) …", end=" ", flush=True)
    df = yf.download(ticker, start=START, end=END, progress=False, auto_adjust=True)
    if df.empty:
        print("EMPTY")
        return pd.Series(dtype=float, name=name)
    # yfinance ≥0.2 returns MultiIndex columns: ("Close", ticker)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    col = "Close" if "Close" in df.columns else df.columns[0]
    s = df[col].copy()
    s.name = name
    s.index = pd.to_datetime(s.index)
    pd.DataFrame(s).to_parquet(path)
    print(f"{len(s)} rows  [{s.index[0].date()} → {s.index[-1].date()}]")
    return s


def load_or_fetch_fred(name: str, series_id: str) -> pd.Series:
    """Return monthly FRED series cached as Parquet."""
    path = RAW_DIR / f"{name}.parquet"
    if path.exists():
        s = pd.read_parquet(path).squeeze()
        print(f"  [cache] {name}")
        return s
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    print(f"  [fetch] {name} ({series_id}) …", end=" ", flush=True)
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        from io import StringIO
        raw = pd.read_csv(StringIO(resp.text))
        # FRED CSV uses 'observation_date' or 'DATE' as the date column
        date_col = next((c for c in raw.columns if "date" in c.lower()), raw.columns[0])
        raw[date_col] = pd.to_datetime(raw[date_col])
        raw = raw.set_index(date_col)
        raw.index.name = "date"
        raw.columns = [name]
        raw = raw[raw.index >= pd.Timestamp(START)]
        raw.replace(".", np.nan, inplace=True)
        raw = raw.astype(float)
        s = raw[name].dropna()
        s.index = pd.to_datetime(s.index)
        pd.DataFrame(s).to_parquet(path)
        print(f"{len(s)} rows  [{s.index[0].date()} → {s.index[-1].date()}]")
        return s
    except Exception as e:
        print(f"ERROR: {e}")
        return pd.Series(dtype=float, name=name)


def monthly_returns(daily: pd.Series) -> pd.Series:
    """Month-end resample → pct_change."""
    m = daily.resample("ME").last()
    return m.pct_change().dropna()


def monthly_last(monthly: pd.Series) -> pd.Series:
    """Resample a monthly series to consistent month-end index."""
    return monthly.resample("ME").last()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — FETCH & CACHE
# ══════════════════════════════════════════════════════════════════════════════

print("\nFetching data …")

nifty     = load_or_fetch_yf("Nifty50",    "^NSEI")
dxy       = load_or_fetch_yf("DXY",        "DX-Y.NYB")
india_vix = load_or_fetch_yf("IndiaVIX",   "^INDIAVIX")
gold      = load_or_fetch_yf("Gold",        "GLD")
brent     = load_or_fetch_yf("Brent",      "BZ=F")

india10y  = load_or_fetch_fred("India10Y",  "INDIRLTLT01STM")
rbi_repo  = load_or_fetch_fred("RBI_Repo",  "IRSTCB01INM156N")
iip       = load_or_fetch_fred("IIP",       "INDPROINDMISMEI")
cpi_india = load_or_fetch_fred("CPI_India", "INDCPIALLMINMEI")

all_series = {
    "Nifty50":   nifty,
    "DXY":       dxy,
    "IndiaVIX":  india_vix,
    "Gold":      gold,
    "Brent":     brent,
    "India10Y":  india10y,
    "RBI_Repo":  rbi_repo,
    "IIP":       iip,
    "CPI_India": cpi_india,
}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — AVAILABILITY CHECK
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 1: AVAILABILITY CHECK")
avail: dict = {}

fmt = f"  {'Name':<14} {'Rows':>6}  {'Start':<12} {'End':<12}  {'Null%':>7}"
print(fmt)
print("  " + "-" * 58)

for name, s in all_series.items():
    if s.empty:
        print(f"  {name:<14} {'N/A':>6}  {'N/A':<12} {'N/A':<12}  {'N/A':>7}")
        avail[name] = {"rows": 0, "start": None, "end": None, "null_pct": None}
        continue
    rows   = len(s)
    start  = str(s.index[0].date())
    end    = str(s.index[-1].date())
    nulls  = float(s.isna().mean() * 100)
    print(f"  {name:<14} {rows:>6}  {start:<12} {end:<12}  {nulls:>6.2f}%")
    avail[name] = {"rows": rows, "start": start, "end": end, "null_pct": round(nulls, 4)}

report["section1_availability"] = avail
hint("Series with high null% or late start constrain your earliest usable walk-forward date.")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — DXY vs NIFTY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 2: DXY vs NIFTY")

nifty_mr = monthly_returns(nifty)
dxy_mr   = monthly_returns(dxy)

aligned  = pd.concat([nifty_mr.rename("nifty"), dxy_mr.rename("dxy")], axis=1).dropna()

# full-period correlation
full_corr = float(aligned["nifty"].corr(aligned["dxy"]))
print(f"\n  Full-period Nifty/DXY monthly return correlation : {full_corr:+.4f}")

# rolling 12m correlation
roll12 = (
    aligned["nifty"]
    .rolling(12)
    .corr(aligned["dxy"])
    .dropna()
)
r12_mean = float(roll12.mean())
r12_min  = float(roll12.min())
r12_max  = float(roll12.max())
print(f"  Rolling 12m correlation  — mean: {r12_mean:+.4f}  min: {r12_min:+.4f}  max: {r12_max:+.4f}")

# avg Nifty return: DXY up vs down months
nifty_dxy_up   = float(aligned.loc[aligned["dxy"] > 0, "nifty"].mean())
nifty_dxy_down = float(aligned.loc[aligned["dxy"] < 0, "nifty"].mean())
print(f"  Avg Nifty monthly ret when DXY UP  : {nifty_dxy_up:+.4f}  ({nifty_dxy_up*100:+.2f}%)")
print(f"  Avg Nifty monthly ret when DXY DOWN: {nifty_dxy_down:+.4f}  ({nifty_dxy_down*100:+.2f}%)")

# % of trading days DXY above 200d SMA
dxy_clean = dxy.dropna()
dxy_200   = dxy_clean.rolling(200).mean()
pct_above_200 = float((dxy_clean > dxy_200).mean() * 100)
print(f"\n  % of trading days DXY > 200d SMA   : {pct_above_200:.2f}%")

# avg streak length (months) where DXY above 200d SMA
dxy_monthly     = dxy_clean.resample("ME").last()
dxy_200_monthly = dxy_monthly.rolling(12).mean()
above_flag      = (dxy_monthly > dxy_200_monthly).astype(int)

streaks, cur = [], 0
for v in above_flag:
    if v == 1:
        cur += 1
    else:
        if cur > 0:
            streaks.append(cur)
        cur = 0
if cur > 0:
    streaks.append(cur)

avg_streak = float(np.mean(streaks)) if streaks else 0.0
print(f"  Avg length of DXY>200m SMA streaks  : {avg_streak:.1f} months")

report["section2_dxy_nifty"] = {
    "full_corr": round(full_corr, 6),
    "roll12_corr_mean": round(r12_mean, 6),
    "roll12_corr_min":  round(r12_min, 6),
    "roll12_corr_max":  round(r12_max, 6),
    "avg_nifty_ret_dxy_up":   round(nifty_dxy_up, 6),
    "avg_nifty_ret_dxy_down": round(nifty_dxy_down, 6),
    "pct_days_dxy_above_200sma": round(pct_above_200, 4),
    "avg_streak_months_dxy_above_200sma": round(avg_streak, 2),
}
hint(
    f"DXY/Nifty corr {full_corr:+.2f} (rolling range [{r12_min:+.2f},{r12_max:+.2f}]) "
    f"suggests DXY is a {('weak','moderate')[abs(full_corr)>0.3]} macro filter. "
    f"Nifty earns {nifty_dxy_down*100:+.1f}% on average in DXY-down months vs "
    f"{nifty_dxy_up*100:+.1f}% in DXY-up months."
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — BRENT vs DXY REDUNDANCY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 3: BRENT vs DXY REDUNDANCY")

brent_mr = monthly_returns(brent)
tri = pd.concat(
    [nifty_mr.rename("nifty"), dxy_mr.rename("dxy"), brent_mr.rename("brent")],
    axis=1,
).dropna()

brent_dxy_corr = float(tri["brent"].corr(tri["dxy"]))
print(f"\n  Full-period Brent/DXY monthly return correlation : {brent_dxy_corr:+.4f}")

# partial correlation: residuals of Brent~DXY vs Nifty
from numpy.linalg import lstsq

X_dxy   = np.column_stack([np.ones(len(tri)), tri["dxy"].values])
brent_v = tri["brent"].values
coef, *_ = lstsq(X_dxy, brent_v, rcond=None)
brent_resid = brent_v - X_dxy @ coef

partial_corr = float(np.corrcoef(brent_resid, tri["nifty"].values)[0, 1])
print(f"  Partial corr (Brent⊥DXY) vs Nifty   : {partial_corr:+.4f}")
print(f"  (i.e. independent India-relevant info in Brent beyond DXY)")

report["section3_brent_dxy"] = {
    "brent_dxy_corr": round(brent_dxy_corr, 6),
    "partial_corr_brent_perp_dxy_vs_nifty": round(partial_corr, 6),
}
hint(
    f"Brent/DXY corr {brent_dxy_corr:+.2f}; after removing DXY, Brent's partial corr "
    f"with Nifty is {partial_corr:+.2f}. "
    + ("Brent adds independent signal — keep it."
       if abs(partial_corr) > 0.1
       else "Brent is largely redundant with DXY for Nifty prediction.")
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — IIP REGIME CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 4: IIP REGIME CLASSIFICATION")

iip_m   = monthly_last(iip).dropna()
cpi_m   = monthly_last(cpi_india).dropna()

# IIP YoY
iip_yoy_raw      = iip_m.pct_change(12).dropna()
iip_yoy_smoothed = iip_m.rolling(3).mean().pct_change(12).dropna()

std_raw      = float(iip_yoy_raw.std())
std_smoothed = float(iip_yoy_smoothed.std())
print(f"\n  IIP YoY (raw)      std dev : {std_raw:.4f}")
print(f"  IIP YoY (smoothed) std dev : {std_smoothed:.4f}")
print(f"  Noise reduction            : {(1 - std_smoothed/std_raw)*100:.1f}%")

# CPI YoY
cpi_yoy = cpi_m.pct_change(12).dropna()
cpi_mean = float(cpi_yoy.mean())

# Align all three
reg_df = pd.concat(
    [iip_yoy_smoothed.rename("iip"), cpi_yoy.rename("cpi")],
    axis=1,
).dropna()

# IIP improving = positive YoY (level above year-ago)
# We measure "improving" month-on-month change in smoothed YoY
iip_mom = reg_df["iip"].diff()

def classify(row):
    improving = row["iip_mom"] > 0
    hot_cpi   = row["cpi"] > cpi_mean
    if   improving and not hot_cpi: return "GOLDILOCKS"
    elif improving and hot_cpi:     return "REFLATION"
    elif not improving and hot_cpi: return "STAGFLATION"
    else:                           return "DEFLATION"

reg_df2 = pd.concat([reg_df, iip_mom.rename("iip_mom")], axis=1).dropna()
reg_df2["regime"] = reg_df2.apply(classify, axis=1)

regime_counts = reg_df2["regime"].value_counts()
total_months  = len(reg_df2)

print(f"\n  Regime distribution  (n={total_months} months, CPI mean={cpi_mean:.4f})")
regime_report: dict = {}
for regime in ["GOLDILOCKS", "REFLATION", "STAGFLATION", "DEFLATION"]:
    cnt = int(regime_counts.get(regime, 0))
    pct = cnt / total_months * 100
    print(f"    {regime:<14} {cnt:>4} months  ({pct:.1f}%)")
    regime_report[regime] = {"count": cnt, "pct": round(pct, 2)}

report["section4_iip_regime"] = {
    "iip_yoy_raw_std":      round(std_raw, 6),
    "iip_yoy_smoothed_std": round(std_smoothed, 6),
    "cpi_mean_yoy":         round(cpi_mean, 6),
    "total_months":         total_months,
    "regime_distribution":  regime_report,
}
dominant = regime_counts.idxmax()
hint(
    f"Dominant regime is {dominant} ({regime_counts.max()/total_months*100:.0f}% of months). "
    f"Smoothing reduces IIP noise by {(1-std_smoothed/std_raw)*100:.0f}% — "
    f"use smoothed YoY for regime entry signals."
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — YIELD CURVE SPREAD
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 5: YIELD CURVE SPREAD")

y10  = monthly_last(india10y).dropna()
repo = monthly_last(rbi_repo).dropna()

# FRED yields are in % (e.g. 7.5 means 7.5%); convert to bps for display/thresholds
spread_pct = (y10 - repo).dropna().rename("spread")   # in % points
spread     = (spread_pct * 100).rename("spread")       # in bps

sp_mean = float(spread.mean())
sp_std  = float(spread.std())
sp_min  = float(spread.min())
sp_min_date = str(spread.idxmin().date())
sp_max  = float(spread.max())
sp_max_date = str(spread.idxmax().date())
sp_last = float(spread.iloc[-1])
sp_last_date = str(spread.index[-1].date())

print(f"\n  Mean   : {sp_mean:.1f} bps")
print(f"  Std    : {sp_std:.1f} bps")
print(f"  Min    : {sp_min:.1f} bps  on {sp_min_date}")
print(f"  Max    : {sp_max:.1f} bps  on {sp_max_date}")
print(f"  Latest : {sp_last:.1f} bps  as of {sp_last_date}")

pct_below_100 = float((spread < 100).mean() * 100)
pct_below_50  = float((spread < 50).mean()  * 100)
pct_below_0   = float((spread < 0).mean()   * 100)
print(f"\n  Spread < 100 bps : {pct_below_100:.1f}% of months")
print(f"  Spread <  50 bps : {pct_below_50:.1f}% of months")
print(f"  Spread <   0 bps : {pct_below_0:.1f}% of months")

# periods where spread < 50 bps
below50 = (spread < 50).astype(int)
periods_50: list = []
in_period = False
p_start = None

for dt, val in below50.items():
    if val == 1 and not in_period:
        in_period = True
        p_start   = dt
    elif val == 0 and in_period:
        in_period  = False
        p_end      = dt
        sub        = spread[p_start:p_end]
        duration   = len(sub)
        min_spread = float(sub.min())
        periods_50.append({
            "start":      str(p_start.date()),
            "end":        str(p_end.date()),
            "duration_m": duration,
            "min_spread": round(min_spread, 2),
        })
if in_period:
    sub      = spread[p_start:]
    duration = len(sub)
    min_sp   = float(sub.min())
    periods_50.append({
        "start":      str(p_start.date()),
        "end":        "ongoing",
        "duration_m": duration,
        "min_spread": round(min_sp, 2),
    })

if periods_50:
    print(f"\n  Periods with spread < 50 bps:")
    print(f"    {'Start':<12} {'End':<12} {'Dur(m)':>7}  {'Min Spread':>11}")
    print(f"    {'-'*48}")
    for p in periods_50:
        print(f"    {p['start']:<12} {p['end']:<12} {p['duration_m']:>7}  {p['min_spread']:>9.1f} bps")
else:
    print("  No periods found with spread < 50 bps.")

report["section5_yield_spread"] = {
    "mean": round(sp_mean, 4),
    "std":  round(sp_std, 4),
    "min":  round(sp_min, 4), "min_date": sp_min_date,
    "max":  round(sp_max, 4), "max_date": sp_max_date,
    "latest": round(sp_last, 4), "latest_date": sp_last_date,
    "pct_below_100bps": round(pct_below_100, 2),
    "pct_below_50bps":  round(pct_below_50,  2),
    "pct_below_0bps":   round(pct_below_0,   2),
    "periods_below_50bps": periods_50,
}
hint(
    f"Spread averages {sp_mean:.0f} bps (std {sp_std:.0f} bps); "
    f"dips below 50 bps ({pct_below_50:.0f}% of months) / inversion "
    f"({pct_below_0:.0f}% of months) signal RBI tightening — potential risk-off trigger."
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — VIX Z-SCORE LOOKBACK
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 6: VIX Z-SCORE LOOKBACK")

vix_daily   = india_vix.dropna()
vix_monthly = vix_daily.resample("ME").last().dropna()

vix_report: dict = {}

for lb in [12, 24]:
    roll_mean  = vix_monthly.rolling(lb).mean()
    roll_std   = vix_monthly.rolling(lb).std()
    z          = ((vix_monthly - roll_mean) / roll_std).dropna()
    n          = len(z)

    gt1  = int((z > 1.0).sum());  gt1_pct  = gt1  / n * 100
    gt15 = int((z > 1.5).sum());  gt15_pct = gt15 / n * 100
    gt2  = int((z > 2.0).sum());  gt2_pct  = gt2  / n * 100

    print(f"\n  Lookback {lb}m  (n={n} months):")
    print(f"    z > 1.0 : {gt1:>3} months  ({gt1_pct:.1f}%)")
    print(f"    z > 1.5 : {gt15:>3} months  ({gt15_pct:.1f}%)")
    print(f"    z > 2.0 : {gt2:>3} months  ({gt2_pct:.1f}%)")

    vix_report[f"lookback_{lb}m"] = {
        "n_months": n,
        "gt1_0":  {"count": gt1,  "pct": round(gt1_pct,  2)},
        "gt1_5":  {"count": gt15, "pct": round(gt15_pct, 2)},
        "gt2_0":  {"count": gt2,  "pct": round(gt2_pct,  2)},
    }

report["section6_vix_zscore"] = vix_report
hint(
    "If z>1.5 triggers fewer than 10% of months, it's a selective enough signal "
    "to use as a risk-off entry filter without over-trading."
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — WALK-FORWARD FEASIBILITY
# ══════════════════════════════════════════════════════════════════════════════

section("SECTION 7: WALK-FORWARD FEASIBILITY")

print()
actual_starts: dict = {}
for name, s in all_series.items():
    if s.empty or s.dropna().empty:
        actual_starts[name] = None
        print(f"  {name:<14} : N/A")
    else:
        first = s.dropna().index[0]
        actual_starts[name] = str(first.date())
        print(f"  {name:<14} : {first.date()}")

valid_starts = [pd.Timestamp(v) for v in actual_starts.values() if v is not None]
latest_start = max(valid_starts) if valid_starts else None

print(f"\n  Latest start across all series : {latest_start.date() if latest_start else 'N/A'}")

# walk-forward folds: 3-yr train + 1-yr test, before March 2026
horizon    = pd.Timestamp("2026-03-01")
train_yrs  = 3
test_yrs   = 1
fold_yrs   = train_yrs + test_yrs   # 4 years per fold

folds = 0
if latest_start:
    t = latest_start
    while t + pd.DateOffset(years=fold_yrs) <= horizon:
        folds += 1
        t += pd.DateOffset(years=test_yrs)

print(f"  Complete 3yr-train + 1yr-test folds before Mar 2026 : {folds}")

report["section7_walkforward"] = {
    "actual_starts":    actual_starts,
    "latest_start":     str(latest_start.date()) if latest_start else None,
    "horizon":          "2026-03-01",
    "train_years":      train_yrs,
    "test_years":       test_yrs,
    "complete_folds":   folds,
}
hint(
    f"With {folds} complete folds, "
    + ("walk-forward validation is feasible — enough out-of-sample periods to be meaningful."
       if folds >= 3
       else "walk-forward validation is tight — consider shortening the training window or using more granular folds.")
)


# ══════════════════════════════════════════════════════════════════════════════
# SAVE REPORT
# ══════════════════════════════════════════════════════════════════════════════

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(f"\n{'='*70}")
print(f"  Report saved → {REPORT_PATH.relative_to(BASE_DIR)}")
print(f"{'='*70}\n")
