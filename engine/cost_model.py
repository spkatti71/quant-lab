"""India-specific transaction cost model for NSE/MCX trades."""

from config import (
    DEFAULT_BROKERAGE,
    DEFAULT_STT_INTRADAY,
    DEFAULT_STT_DELIVERY,
)


class IndiaCostModel:
    """Calculates all-in transaction costs for Indian equity/commodity trades.

    Cost components applied per trade leg (buy or sell):
      - STT (Securities Transaction Tax): charged on sell side only
          intraday equity: 0.025% of turnover
          delivery equity: 0.1% of turnover
      - Brokerage: flat fee per executed order (default ₹20)
      - Exchange transaction charges: NSE ~0.00325% of turnover (not yet wired)
      - SEBI turnover fee: ₹10 per crore of turnover (not yet wired)
      - GST: 18% on (brokerage + exchange charges) (not yet wired)
      - Stamp duty: 0.015% on buy side for delivery; 0.003% intraday (not yet wired)
    """

    def __init__(
        self,
        brokerage: float = DEFAULT_BROKERAGE,
        stt_intraday: float = DEFAULT_STT_INTRADAY,
        stt_delivery: float = DEFAULT_STT_DELIVERY,
    ):
        self.brokerage = brokerage
        self.stt_intraday = stt_intraday
        self.stt_delivery = stt_delivery

    def calculate(
        self,
        price: float,
        qty: int,
        trade_type: str,  # 'intraday' or 'delivery'
    ) -> dict:
        """Calculate total transaction cost for a single trade leg.

        Args:
            price: Execution price per share/unit.
            qty: Number of shares/units traded.
            trade_type: 'intraday' or 'delivery'.

        Returns:
            dict with 'stt', 'brokerage', and 'total' keys (all in ₹).
        """
        turnover = price * qty

        # STT — applied on sell side; caller responsible for applying only on sell
        stt_rate = self.stt_intraday if trade_type == 'intraday' else self.stt_delivery
        stt = turnover * stt_rate

        # Flat brokerage per order
        brokerage = self.brokerage

        # TODO: add exchange charges, SEBI fee, GST, stamp duty
        total = stt + brokerage

        return {
            'stt': round(stt, 4),
            'brokerage': round(brokerage, 4),
            'total': round(total, 4),
        }
