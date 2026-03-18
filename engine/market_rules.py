"""NSE/MCX market rules — trading calendar, session times, lot sizes."""

import pandas_market_calendars as mcal


def load_nse_calendar(start: str, end: str):
    """Load NSE trading calendar and return valid trading days in range.

    Args:
        start: Start date string, e.g. '2023-01-01'.
        end: End date string, e.g. '2023-12-31'.

    Returns:
        pandas DatetimeIndex of valid NSE trading sessions.
    """
    nse = mcal.get_calendar('NSE')
    schedule = nse.schedule(start_date=start, end_date=end)
    return mcal.date_range(schedule, frequency='1D')


def is_trading_day(date: str) -> bool:
    """Return True if the given date is an NSE trading day."""
    sessions = load_nse_calendar(date, date)
    return len(sessions) > 0
