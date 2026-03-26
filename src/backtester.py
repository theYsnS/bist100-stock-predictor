"""Backtesting engine for trading strategy evaluation."""

import numpy as np


class Backtester:
    """Simulate and evaluate trading strategies based on predictions."""

    def __init__(self, initial_capital: float = 100000.0, commission: float = 0.001):
        self.initial_capital = initial_capital
        self.commission = commission

    def run(
        self, actual_prices: np.ndarray, predicted_prices: np.ndarray
    ) -> dict:
        """Run backtest with a simple long/short strategy.

        Buy when predicted > current, sell when predicted < current.
        """
        capital = self.initial_capital
        position = 0.0
        trades = []
        portfolio_values = [capital]

        for i in range(len(actual_prices) - 1):
            current_price = actual_prices[i]
            predicted_next = predicted_prices[i]

            if predicted_next > current_price and position == 0:
                shares = capital / current_price
                cost = shares * current_price * self.commission
                position = shares
                capital = -cost
                trades.append({"type": "BUY", "price": current_price, "shares": shares})

            elif predicted_next < current_price and position > 0:
                revenue = position * current_price
                cost = revenue * self.commission
                capital = revenue - cost
                trades.append({"type": "SELL", "price": current_price, "shares": position})
                position = 0.0

            portfolio_value = capital + position * current_price
            portfolio_values.append(portfolio_value)

        # Close final position
        if position > 0:
            capital += position * actual_prices[-1]
            position = 0

        portfolio_values = np.array(portfolio_values)
        returns = np.diff(portfolio_values) / portfolio_values[:-1]

        total_return = (capital - self.initial_capital) / self.initial_capital
        sharpe = self._sharpe_ratio(returns)
        max_dd = self._max_drawdown(portfolio_values)

        winning = sum(1 for t in trades if t["type"] == "SELL" and len(trades) > 1)

        return {
            "total_return": float(total_return),
            "total_return_pct": f"{total_return * 100:.2f}%",
            "final_capital": float(capital),
            "sharpe_ratio": float(sharpe),
            "max_drawdown": float(max_dd),
            "total_trades": len(trades),
            "portfolio_values": portfolio_values.tolist(),
        }

    @staticmethod
    def _sharpe_ratio(returns: np.ndarray, risk_free: float = 0.02) -> float:
        """Annualized Sharpe ratio."""
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0
        excess = returns - risk_free / 252
        return float(np.mean(excess) / np.std(excess) * np.sqrt(252))

    @staticmethod
    def _max_drawdown(portfolio_values: np.ndarray) -> float:
        """Calculate maximum drawdown."""
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (peak - portfolio_values) / peak
        return float(np.max(drawdown))
