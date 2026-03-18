# quant-lab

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

## Allocation Module

The `allocation/` package implements a **monthly tactical rebalancing model** for Indian markets.

### Signals

| Signal | Source | Interpretation |
|--------|--------|----------------|
| **Nifty PE** | NSE trailing PE ratio | < 18 → cheap (+1); > 30 → rich (-1) |
| **ERP** (Equity Risk Premium) | Earnings yield − 10Y G-Sec yield | Positive → equity attractive (+1) |
| **Nifty momentum** | Price vs. 200-DMA | Above SMA → risk-on (+1) |
| **Gold trend** | Price vs. 50-DMA | Gold above SMA → risk-off, add gold (-1) |

Each signal scores **−1 / 0 / +1**. The composite score (−4 to +4) shifts weights from a 60/30/10 equity-debt-gold base, clamped to configurable min/max bounds.

### Regime classification

| Composite score | Regime |
|-----------------|--------|
| ≥ +2 | Bullish — overweight equity |
| −1 to +1 | Neutral — hold base weights |
| ≤ −2 | Bearish — underweight equity, overweight debt/gold |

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
