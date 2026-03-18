"""Global configuration and directory paths for quant-lab."""

from pathlib import Path

# ── Directory layout ──────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent.resolve()
DATA_RAW_DIR    = BASE_DIR / 'data' / 'raw'
DATA_CACHE_DIR  = BASE_DIR / 'data' / 'cache'
REPORTS_DIR     = BASE_DIR / 'reports'

# ── Capital defaults ───────────────────────────────────────────────────────────
DEFAULT_CAPITAL = 100_000          # ₹1,00,000 starting capital

# ── Transaction cost defaults ──────────────────────────────────────────────────
DEFAULT_BROKERAGE        = 20      # ₹20 flat per order (Zerodha/Dhan style)
DEFAULT_STT_INTRADAY     = 0.00025 # 0.025% of turnover on sell side
DEFAULT_STT_DELIVERY     = 0.001   # 0.1%  of turnover on sell side

# ── Rebalancing frequency defaults ────────────────────────────────────────────
ROTATION_FREQUENCY       = "monthly"   # "monthly" | "quarterly" | "half-yearly"
DRIFT_BREACH_THRESHOLD   = 0.10        # emergency rebalance if any weight drifts > 10%

# ── Debt instruments ───────────────────────────────────────────────────────────
# The total debt bucket is split between short-duration (liquid) and
# long-duration (gilt) based on the macro regime and G-Sec yield direction.
DEBT_INSTRUMENTS = {
    "liquid": "LIQUIDBEES.NS",   # near-zero duration; stable NAV; cash equivalent
    "gilt":   "NIFTYGILT.NS",    # long-duration government bond ETF; rate-sensitive
}
