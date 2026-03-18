"""Base strategy abstract class for quant-lab."""

from abc import ABC, abstractmethod
from typing import Literal

import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class that all strategies must inherit from."""

    timeframe: Literal['1D', '1W', '15min', '1min'] = '1D'

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate buy/sell signals from OHLCV data.

        Args:
            df: DataFrame with OHLCV columns.

        Returns:
            DataFrame with a 'signal' column added (1=buy, -1=sell, 0=hold).
        """
        ...

    @abstractmethod
    def get_params(self) -> dict:
        """Return the strategy's configurable parameters as a dict."""
        ...

    @abstractmethod
    def describe(self) -> str:
        """Return a human-readable description of the strategy."""
        ...
