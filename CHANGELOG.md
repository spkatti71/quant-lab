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

---

## v2.0 — March 2026

### What Changed

#### Signal Architecture

- **Z-score lookback: 60m → 36m.** Walk-forward validated; wins 7/9 OOS folds. Shorter window adapts faster to structural rate shifts.
- **VIX signal: direction flag → 12m rolling z-score.** z > 1.5 = fear regime (−1 score), z < −0.5 = complacency (+1 score). Adds risk-on dimension that the binary flag lacked.
- **Yield curve: added as 6th signal.** Spread = India 10Y − RBI Repo. > 150 bps = steep = +1. Data showed flat curve does NOT hurt Indian equities — the original −1 score for flat/inverted removed. India curve flattens for policy reasons, not credit distress.
- **PE signal: DROPPED.** At 5% weight, scored 0 in most months. Ablation test showed Calmar improves without it.
- **DY Spread: DROPPED.** Scored −1 in 96.8% of months — structurally permanent bearish due to India's low dividend yield culture. Was a permanent drag, not a signal.

**Final signal weights: Momentum 45% | ERP 38% | VIX z-score 8% | Yield Curve 9%**

#### Overlay

- **DXY replaced with USDINR (INR=X).** USDINR correlation with Nifty = −0.524 vs DXY = −0.311 (70% more correlated). Nifty averages −0.42%/mo when rupee weakens vs +3.37% when it strengthens — 3.79 pp monthly swing. USDINR fires in 27% of REFLATION months (within 30% threshold). Calmar: 3.88 (USDINR) vs 2.97 (DXY).
- **Brent overlay: DROPPED.** Data showed Brent above 200d SMA is POSITIVE for India equities (+1.74%/mo vs +1.14% below). Wrong direction — Brent signals global risk-on, not a headwind, for India as an EM growth beneficiary.

#### Instruments Fixed

- **Gold: GLD (USD) → GOLDBEES.NS (INR).** Indian investors hold gold in INR — USD price was giving wrong hedging returns.
- **Liquid debt: constant 0.5%/mo synthetic → LIQUIDBEES.NS real ETF.**
- **Gilt debt: duration math proxy → LTGILTBEES.NS from Jul 2016,** with gilt_proxy_return() fallback for Jan 2015 − Jun 2016 gap only.
- **Pre-2018 LOWVOLIETF fallback: 100% JUNIORBEES → 60% JUNIORBEES + 40% LIQUIDBEES.** Defensive blend using real instruments only.

#### Rebalancing

- **Frequency: quarterly → monthly.** Frequency comparison showed monthly wins on all risk-adjusted metrics: Calmar 3.80 vs 3.19 quarterly. Higher transaction cost offset by better drawdown control and faster regime capture.
- Drift override: 10% threshold retained.

#### Data Pipeline

- Nifty: NIFTY_1m_MASTER.csv (local, 1M+ rows, no network dependency in backtest)
- VIX: INDIA_VIX_MASTER.csv (local, 1M+ rows, no network dependency)
- All other series: data/raw/ Parquet cache via loaders.py
- No script calls yfinance or FRED in the backtest loop

#### Gold Spike Normalisation

- Gold monthly returns capped at 8%/month (~1.5 std dev above mean)
- Cap applied in 6 months: Feb 2016, Aug 2019, Apr 2020, Jul 2020, Sep 2025, Jan 2026
- These are geopolitical/COVID safe-haven events outside the model's signal scope. Cap removes 25 pp total return.
- Headline CAGR uses capped series. Uncapped disclosed separately (23.11%).

#### Experiments Conducted (Not Merged)

- **IIP replacing GDP: DROPPED.** IIP over-detects STAGFLATION (28% vs 0% with GDP). In 11 disagreement months, Nifty returned +2.98%/mo — IIP was wrong. Equity markets are forward-looking; IIP is backward-looking.
- **Nifty 50 breadth: DROPPED.** Constituent churn (2–4 changes/year) creates maintenance overhead. No free point-in-time data available.
- **Silver (SILVERBEES.NS): EXCLUDED.** Inception Feb 2022 — only 4 years of history, insufficient for regime validation. Revisit 2027 when 5+ years of multi-regime data available.
- **PCR: DROPPED.** Structurally broken at 2019 (weekly expiry introduction). Retail-dominated market makes contrarian interpretation unreliable.
- **Brent crude overlay: DROPPED** (see overlay section above).

---

### Performance Summary

| Metric | v1 (60m, GLD) | v2 capped | v2 uncapped |
|---|---|---|---|
| CAGR | 23.14% | 21.85% | 23.11% |
| Sharpe | 1.494 | 1.594 | 1.626 |
| Max DD | −8.73% | −6.08% | −6.08% |
| Calmar | 2.65 | 3.59 | 3.80 |
| Wealth ₹10L → | ₹87.45L | ₹77.05L | ₹87.22L |
| Rebalancing | Quarterly | Monthly | Monthly |
| Total cost | — | ₹61,808 | ₹61,808 |
| Cost % capital | — | 6.18% | 6.18% |

---

### Known Limitations

1. **GOLDILOCKS gold dependency:** Scenario C (gold returning equity-like returns) costs significant CAGR. Gold contributed +61.1 pp across 35 GOLDILOCKS months — structurally dependent on gold's 2015–2026 secular bull market.
2. **STAGFLATION/DEFLATION empirically untested:** 0% occurrence in India 2015–2026. Stress test showed drawdown protection is sound but return generation in false alarms (NBFC 2018) is poor. Allocation logic theoretically calibrated only.
3. **GDP annual lag:** Up to 12-month regime transition delay. Mitigation: 4-signal composite (momentum, VIX, yield curve, USDINR overlay) provides early warning before GDP catches up.
4. **Trailing PE:** Uses NSE trailing PE. In earnings upgrade cycles, forward PE would be more accurate. Paid data required.
5. **LTGILTBEES splice:** Gilt proxy used Jan 2015 − Jun 2016 (18 months) before real ETF available.
6. **Survivorship bias in pre-2018 period:** LOWVOLIETF not available; fallback to JUNIORBEES+LIQUIDBEES blend overstates defensive option availability.
7. **Gold cap:** 6 tail event months capped at 8%. Uncapped CAGR is 23.11% — 1.26 pp higher than headline figure.

---

### Files Created

| File | Description |
|---|---|
| `allocation/tactical_model.py` | Core model v2: 4-signal composite, 36m lookback, USDINR overlay |
| `data/loaders.py` | Centralised data loader — single source of truth, Parquet cache |
| `research/walk_forward.py` | OOS walk-forward validation (9 folds, 36m rolling) |
| `research/iip_experiment.py` | IIP vs GDP regime experiment |
| `research/stagflation_stress_test.py` | Synthetic stress scenarios for untested regimes |
| `research/usdinr_vs_dxy.py` | USDINR vs DXY overlay precision test |
| `reports/csv/v2_monthly_allocation_returns.csv` | Per-month allocation, signals, returns, costs (124 rows) |
| `reports/csv/v2_annual_summary.csv` | Per-year summary with regime, fired counts, alpha (12 rows) |
| `reports/pdf/allocation_model_v2.pdf` | v2 tearsheet (2 pages) |

---

*Built with: Python 3.12, yfinance, pandas, numpy, reportlab | Data: NSE (1-min master CSV), FRED (CPI, GSec, GDP), RBI*
