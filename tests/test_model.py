"""Tests for stock prediction model."""

import unittest
import numpy as np
from src.backtester import Backtester


class TestBacktester(unittest.TestCase):
    def setUp(self):
        self.bt = Backtester(initial_capital=100000)

    def test_profitable_strategy(self):
        actual = np.array([100, 105, 110, 108, 115, 120])
        predicted = np.array([102, 108, 112, 106, 118, 122])
        results = self.bt.run(actual, predicted)
        self.assertIn("total_return", results)
        self.assertIn("sharpe_ratio", results)

    def test_max_drawdown(self):
        values = np.array([100, 110, 90, 95, 80, 120])
        dd = Backtester._max_drawdown(values)
        self.assertGreater(dd, 0)
        self.assertLessEqual(dd, 1)

    def test_sharpe_ratio(self):
        returns = np.random.normal(0.001, 0.02, 252)
        sharpe = Backtester._sharpe_ratio(returns)
        self.assertIsInstance(sharpe, float)


if __name__ == "__main__":
    unittest.main()
