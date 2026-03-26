"""Data loading and preprocessing for stock prediction."""

from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


class BISTDataLoader:
    """Load and preprocess BIST100 stock data."""

    def __init__(self, ticker: str = "XU100.IS", sequence_length: int = 60):
        self.ticker = ticker
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._data: Optional[pd.DataFrame] = None

    def fetch_data(
        self, start_date: str = "2020-01-01", end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Fetch stock data from Yahoo Finance."""
        df = yf.download(self.ticker, start=start_date, end=end_date)
        if df.empty:
            raise ValueError(f"No data found for {self.ticker}")

        df = self._add_technical_indicators(df)
        df.dropna(inplace=True)
        self._data = df
        return df

    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators."""
        close = df["Close"]

        # Simple Moving Averages
        df["SMA_20"] = close.rolling(window=20).mean()
        df["SMA_50"] = close.rolling(window=50).mean()

        # Exponential Moving Average
        df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
        df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

        # MACD
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))

        # Bollinger Bands
        sma20 = df["SMA_20"]
        std20 = close.rolling(window=20).std()
        df["BB_Upper"] = sma20 + (std20 * 2)
        df["BB_Lower"] = sma20 - (std20 * 2)

        # Volume change
        df["Volume_Change"] = df["Volume"].pct_change()

        return df

    def prepare_sequences(
        self, test_ratio: float = 0.2
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create training and test sequences."""
        if self._data is None:
            raise RuntimeError("Call fetch_data() first")

        features = [
            "Close", "Volume", "SMA_20", "SMA_50", "MACD",
            "RSI", "BB_Upper", "BB_Lower",
        ]
        data = self._data[features].values

        scaled = self.scaler.fit_transform(data)

        X, y = [], []
        for i in range(self.sequence_length, len(scaled)):
            X.append(scaled[i - self.sequence_length : i])
            y.append(scaled[i, 0])  # Close price

        X, y = np.array(X), np.array(y)

        split = int(len(X) * (1 - test_ratio))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        return X_train, X_test, y_train, y_test

    def inverse_transform_price(self, scaled_price: np.ndarray) -> np.ndarray:
        """Convert scaled predictions back to actual prices."""
        n_features = self.scaler.n_features_in_
        dummy = np.zeros((len(scaled_price), n_features))
        dummy[:, 0] = scaled_price.flatten()
        return self.scaler.inverse_transform(dummy)[:, 0]

    @property
    def data(self) -> Optional[pd.DataFrame]:
        return self._data
