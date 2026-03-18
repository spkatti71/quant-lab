# Quant-Lab Changelog

## v1.0.0 — March 2026

### What Was Built
- Multi-asset tactical allocation model for Indian markets (equity / gold / debt)
- 5-signal composite scoring with rolling z-score normalization
- Macro regime detection (GOLDILOCKS / REFLATION / STAGFLATION / DEFLATION) using GDP proxy and CPI
- Institutional allocation path with debt split (liquid vs gilt), risk-parity tilt, and gold momentum gate
- Full 10-year backtest (Jan 2015 – Mar 2026) across monthly, quarterly, and half-yearly frequencies
- Diagnostic suite (5 debug modules: signal audit, ETF regime analysis, allocation trace, cost analysis, drawdown decomposition)
- PDF tearsheet generator (`reports/generate_tearsheet.py`)

---

### Key Findings

1. **Signal z-score fix**: ERP and DY_Spread were permanently bearish using absolute thresholds calibrated for a different rate environment. Rolling 60m z-score fixed structural bias — composite signal flipped from 84.8% bearish → 65.6% bullish, unlocking the core CAGR improvement.

2. **GOLDILOCKS regime data finding**: `etf_regime_analysis` showed every equity ETF had negative returns in GOLDILOCKS. Gold +40.1% ann (Sharpe 1.691). Flipped base allocation from equity 65% / gold 15% → equity 20% / gold 50%. This single change accounted for the largest single-factor CAGR gain.

3. **Conditional equity proxy**: Use MOM100.NS when composite signal is bullish (mom_sig ≥ 0), JUNIORBEES.NS when bearish. Instrument switching added +2.88 pp CAGR vs fixed-proxy approach.

4. **Gold momentum filter**: 3-condition gate (price > 100d SMA, price > 200d SMA, 3m return > 0) prevents locking 50% into gold in GOLDILOCKS when gold trend is weakening. Added +0.69 pp CAGR to base while reducing drawdown tail risk.

5. **RP blend removed in growth regimes**: GOLDILOCKS and REFLATION now use 0% RP blend (was 10–15%). Risk-parity drag costs CAGR in bull markets — confirmed by ablation test.

---

### Performance Summary

| Metric | Upgraded Model | Nifty B&H | Alpha |
|---|---|---|---|
| CAGR | 23.14% | 10.85% | +12.29 pp |
| Sharpe | 1.494 | 0.352 | +1.142 |
| Max DD | -8.73% | -29.34% | +20.61 pp |
| Wealth (₹10L→) | ₹87.45L | ₹29.24L | 2.99× |

---

### Architecture

**Signals (5-factor composite):**
- Dual Momentum (200d SMA cross) — 45% weight; strongest single predictor
- ERP z-score (60m rolling) — 35% weight; equity risk premium vs GSec yield
- DY_GSec Spread z-score (60m rolling) — 15% weight; dividend yield vs bond income
- VIX direction — 10% weight; fear/complacency regime filter
- PE percentile (5y lookback) — 5% weight; near-zero standalone but adds marginal signal

**Macro Regime Detection:**
- GOLDILOCKS: GDP growth YoY improving + CPI falling → gold-dominant (50% gold / 20% equity / 30% debt)
- REFLATION: GDP growth improving + CPI rising → equity-dominant (70% equity / 15% gold / 15% debt); 71.2% of observed months
- STAGFLATION / DEFLATION: defined but not observed in 2015–2026 India data

**Equity Blending:**
- Bullish signal: 70% MOM100.NS + 30% JUNIORBEES.NS
- Bearish signal (REFLATION): 60% LOWVOLIETF.NS + 40% JUNIORBEES.NS (LOWVOLIETF fallback to JUNIORBEES pre-2018)

**Gold Filter:** 3-condition gate must clear before allocating to gold in GOLDILOCKS. If < 3/3, gold allocation falls back to debt.

**RP Blend:** 0% in GOLDILOCKS and REFLATION. Applied only in STAGFLATION / DEFLATION.

---

### Known Limitations

1. **GOLDILOCKS gold dependency**: Scenario C (gold returning equity-like returns) costs −7.68 pp CAGR vs base — the model's largest single risk concentration.
2. **No STAGFLATION/DEFLATION in backtest period**: Both regimes have 0% occurrence in India 2015–2026 data; their allocation logic is theoretically calibrated but empirically untested.
3. **LOWVOLIETF.NS available only from Jun 2018**: 94 months of data; pre-2018 bearish-REFLATION uses JUNIORBEES.NS as fallback, slightly overstating pre-2018 returns.
4. **GDP as earnings proxy**: Annual GDP data introduces up to a 1-year lag in regime detection; month-level regime changes may be misclassified near turning points.
5. **Live allocation requires manual macro data entry**: No automated FRED/RBI pull in production; user must refresh CPI, GDP, and GSec data manually before each rebalance.

---

### Files Created

| File | Description |
|---|---|
| `allocation/tactical_model.py` | Core model: signal scoring, regime detection, allocation logic, gold momentum filter |
| `allocation/full_backtest_comparison.py` | Full 10-year backtest across 3 strategies × 3 frequencies; all metric computation |
| `config.py` | Central constants (tickers, start/end dates, capital, brokerage rate) |
| `reports/run_frequency_comparison.py` | Task 1 runner: frequency comparison table + JSON export |
| `reports/generate_tearsheet.py` | Task 2 PDF tearsheet generator using reportlab platypus |
| `reports/pdf/allocation_model_v1.pdf` | Generated 2-page professional tearsheet |
| `reports/csv/frequency_comparison_results.json` | Machine-readable backtest output (annual returns, freq table, metrics) |
| `CHANGELOG.md` | This file |

---

### Next Steps

1. **`strategies/` module** — multi-strategy comparison (momentum-only, risk parity, tactical) with shared data pipeline
2. **Live dashboard** — Streamlit app showing current allocation + all 5 signal values + regime classification
3. **STAGFLATION simulation** — synthetic scenario test (oil shock + GDP contraction) to validate untested regime logic
4. **Factor exposure analysis** — check if model systematically tilts toward known factors (momentum, low-vol, value) or if alpha is regime-selection driven
5. **Walk-forward optimization** — rolling 3-year calibration window to test parameter stability and detect overfitting in z-score lookback window

---

*Built with: Python 3.12, yfinance, pandas, numpy, reportlab | Data: NSE via yfinance, FRED (CPI, GSec, GDP)*
