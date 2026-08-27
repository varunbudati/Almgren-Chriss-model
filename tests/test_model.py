import unittest

import numpy as np
import pandas as pd

from Improved_Model import AlmgrenChrissModel, BacktestEngine, OrderBook, QLearningAgent


class FakeMarketData:
    def __init__(self):
        self.data = pd.DataFrame(
            {
                "Open": [100.0, 99.5],
                "High": [101.0, 100.0],
                "Low": [99.0, 98.5],
                "Close": [100.0, 99.0],
                "Volume": [1000, 0],
            },
            index=pd.date_range("2025-01-01 09:30", periods=2, freq="5min"),
        )

    def generate_synthetic_order_book(self, price, timestamp):
        return {
            "timestamp": timestamp,
            "asks": [{"price": price + 0.1, "volume": 50}],
            "bids": [{"price": price - 0.1, "volume": 50}],
        }


class ModelTests(unittest.TestCase):
    def test_risk_neutral_trajectory_is_linear_and_finite(self):
        model = AlmgrenChrissModel(sigma=0, eta=0, lambda_param=0, T=1, N=4)
        trajectory, trades = model.calculate_trajectory(100)
        np.testing.assert_allclose(trajectory, [100, 75, 50, 25, 0])
        np.testing.assert_allclose(trades, [25, 25, 25, 25])

    def test_vwap_prices_volume_beyond_visible_depth(self):
        book = OrderBook()
        book.update({"asks": [], "bids": [{"price": 10, "volume": 2}]})
        self.assertEqual(book.get_vwap("sell", 5), 10)

    def test_backtest_liquidates_and_handles_zero_volume_state(self):
        market = FakeMarketData()
        model = AlmgrenChrissModel(0.2, 0.1, 0.1, 1, 2)
        agent = QLearningAgent(None, [1.0])
        result = BacktestEngine(market, model, agent).run_backtest(
            100, market.data.index[0], market.data.index[-1]
        )
        self.assertAlmostEqual(result["shares_traded"].sum(), 100)
        self.assertEqual(result["remaining_shares"].iloc[-1], 0)


if __name__ == "__main__":
    unittest.main()
