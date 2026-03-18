# quant-lab

India tactical asset allocation model —
**21.85% CAGR (capped) / 23.11% uncapped | Sharpe 1.594 | MaxDD −6.08% | Calmar 3.59 | Jan 2015 – Mar 2026**

A personal backtesting and strategy evaluation lab for **Indian financial markets**.

## Scope

| Market | Instruments |
|--------|-------------|
| NSE Equities | Cash segment stocks, large/mid/small cap |
| NSE Derivatives | NIFTY 50, BANK NIFTY index futures & options |
| MCX Commodities | Crude oil, natural gas, gold, silver |

Supports timeframes from **positional (weekly/daily)** down to **intraday (15-min, 1-min)**.

## Project Layout

```
quant-lab/
├── data/           # Raw downloaded data and processed cache (Parquet)
├── strategies/     # Strategy definitions — inherit from BaseStrategy
├── engine/         # Backtest runner, India cost model, market calendar rules
├── metrics/        # Performance calculators (CAGR, Sharpe, drawdown, win rate)
├── allocation/     # Tactical asset allocation model and rebalancing reports
├── reports/        # Generated PDF tearsheets and CSV trade logs
├── notebooks/      # Exploratory Jupyter notebooks
└── config.py       # Global paths and default constants
```

## Quick Start

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

## Allocation Module (v2.0)

The `allocation/` package implements a **monthly tactical rebalancing model** for Indian markets.
Full 10-year backtest: Jan 2015 – Mar 2026 | ₹10L initial capital | 124 months.

### Signals (v2 — 4-factor composite)

| Signal | Weight | Logic | Lookback |
|--------|--------|-------|----------|
| Dual Momentum (200d SMA) | 45% | Price > SMA → +1 | Daily |
| ERP z-score | 38% | Earnings yield − G-Sec yield | 36m rolling |
| VIX z-score | 8% | z > 1.5 fear / z < −0.5 greed | 12m rolling |
| Yield Curve | 9% | 10Y − Repo > 150 bps → +1 | Monthly |
| USDINR overlay | — | z > 1.5 → equity × 0.65 (REFLATION only) | 12m rolling |

### Regime classification

| Regime | Base Allocation | India 2015–2026 |
|--------|----------------|-----------------|
| GOLDILOCKS (GDP↑, CPI↓) | Eq 20% / Gold 50% / Debt 30% | 28.8% of months |
| REFLATION (GDP↑, CPI↑) | Eq 70% / Gold 15% / Debt 15% | 71.2% of months |
| STAGFLATION / DEFLATION | Defensive | 0% observed |

### Quick example

```python
from allocation.tactical_model import TacticalModel, TacticalSignals

signals = TacticalSignals(
    nifty_pe=22.5,
    gsec_yield_pct=7.1,
    nifty_series=nifty_close,   # pd.Series of daily closes
    gold_series=gold_close,
)
result = TacticalModel().allocate(signals)
print(result)
```

Rebalancing reports are generated via `allocation/rebal_report.py` (PDF export via reportlab planned).

## Cost Model

Transaction costs follow Indian broker conventions: flat ₹20 brokerage per order, STT at 0.025% (intraday) or 0.1% (delivery) on the sell side, with hooks for exchange charges, SEBI fees, GST, and stamp duty.
