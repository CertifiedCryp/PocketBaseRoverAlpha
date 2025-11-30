"""
Unit tests for Avellaneda-Stoikov Model

Tests reservation price, optimal spread, and quote generation.
"""

import pytest
import numpy as np

from core.avellaneda_stoikov import (
    AvellanedaStoikov,
    ASQuote,
    estimate_volatility,
    estimate_order_arrival_rate,
    optimize_gamma,
    MarketMakerState
)


class TestAvellanedaStoikov:
    """Test suite for AvellanedaStoikov"""

    def test_initialization(self):
        """Test initialization with valid parameters"""
        model = AvellanedaStoikov(
            gamma=0.1,
            k=1.5,
            T=300.0,
            max_inventory=1000.0
        )

        assert model.gamma == 0.1
        assert model.k == 1.5
        assert model.T == 300.0
        assert model.max_inventory == 1000.0

    def test_invalid_parameters(self):
        """Test initialization with invalid parameters"""
        with pytest.raises(ValueError):
            AvellanedaStoikov(gamma=-0.1)  # Negative gamma

        with pytest.raises(ValueError):
            AvellanedaStoikov(k=0)  # Zero k

        with pytest.raises(ValueError):
            AvellanedaStoikov(T=-100)  # Negative T

    def test_reservation_price_neutral_inventory(self):
        """Test reservation price with neutral inventory"""
        model = AvellanedaStoikov(gamma=0.1)

        mid_price = 1800.0
        inventory = 0.0  # Neutral
        volatility = 0.02
        time_remaining = 300.0

        r = model.calculate_reservation_price(
            mid_price, inventory, volatility, time_remaining
        )

        # With zero inventory, reservation price equals mid price
        assert r == pytest.approx(mid_price, rel=0.01)

    def test_reservation_price_long_inventory(self):
        """Test reservation price with long inventory"""
        model = AvellanedaStoikov(gamma=0.1)

        mid_price = 1800.0
        inventory = 100.0  # Long
        volatility = 0.02
        time_remaining = 300.0

        r = model.calculate_reservation_price(
            mid_price, inventory, volatility, time_remaining
        )

        # Long inventory should lower reservation price
        assert r < mid_price

    def test_reservation_price_short_inventory(self):
        """Test reservation price with short inventory"""
        model = AvellanedaStoikov(gamma=0.1)

        mid_price = 1800.0
        inventory = -100.0  # Short
        volatility = 0.02
        time_remaining = 300.0

        r = model.calculate_reservation_price(
            mid_price, inventory, volatility, time_remaining
        )

        # Short inventory should raise reservation price
        assert r > mid_price

    def test_optimal_spread(self):
        """Test optimal spread calculation"""
        model = AvellanedaStoikov(gamma=0.1, k=1.5)

        volatility = 0.02
        time_remaining = 300.0

        spread = model.calculate_optimal_spread(volatility, time_remaining)

        # Spread should be positive
        assert spread > 0

    def test_spread_increases_with_volatility(self):
        """Test that spread increases with volatility"""
        model = AvellanedaStoikov(gamma=0.1, k=1.5)

        low_vol_spread = model.calculate_optimal_spread(0.01, 300.0)
        high_vol_spread = model.calculate_optimal_spread(0.05, 300.0)

        assert high_vol_spread > low_vol_spread

    def test_spread_increases_with_time_remaining(self):
        """Test that spread increases with time remaining"""
        model = AvellanedaStoikov(gamma=0.1, k=1.5)

        short_time_spread = model.calculate_optimal_spread(0.02, 60.0)
        long_time_spread = model.calculate_optimal_spread(0.02, 600.0)

        assert long_time_spread > short_time_spread

    def test_generate_quotes_neutral(self):
        """Test quote generation with neutral inventory"""
        model = AvellanedaStoikov(gamma=0.1, k=1.5)

        quote = model.generate_quotes(
            mid_price=1800.0,
            inventory=0.0,
            volatility=0.02,
            time_remaining=300.0
        )

        # Bid should be below mid, ask should be above mid
        assert quote.bid_price < quote.mid_price
        assert quote.ask_price > quote.mid_price

        # Spread should be symmetric around reservation price
        assert abs(quote.reservation_price - quote.bid_price) == pytest.approx(
            abs(quote.ask_price - quote.reservation_price), rel=0.01
        )

    def test_generate_quotes_long_inventory(self):
        """Test quote generation with long inventory"""
        model = AvellanedaStoikov(gamma=0.1, k=1.5)

        quote = model.generate_quotes(
            mid_price=1800.0,
            inventory=100.0,  # Long
            volatility=0.02,
            time_remaining=300.0
        )

        # Reservation price should be below mid (want to sell)
        assert quote.reservation_price < quote.mid_price

        # Both bid and ask should be skewed down
        assert quote.bid_price < 1800.0 - quote.optimal_spread / 2
        assert quote.ask_price < 1800.0 + quote.optimal_spread / 2

    def test_generate_quotes_short_inventory(self):
        """Test quote generation with short inventory"""
        model = AvellanedaStoikov(gamma=0.1, k=1.5)

        quote = model.generate_quotes(
            mid_price=1800.0,
            inventory=-100.0,  # Short
            volatility=0.02,
            time_remaining=300.0
        )

        # Reservation price should be above mid (want to buy)
        assert quote.reservation_price > quote.mid_price

    def test_spread_multiplier(self):
        """Test spread multiplier application"""
        model = AvellanedaStoikov(gamma=0.1, k=1.5)

        # Normal quote
        quote1 = model.generate_quotes(
            mid_price=1800.0,
            inventory=0.0,
            volatility=0.02,
            time_remaining=300.0,
            spread_multiplier=1.0
        )

        # Widened quote (e.g., due to VPIN)
        quote2 = model.generate_quotes(
            mid_price=1800.0,
            inventory=0.0,
            volatility=0.02,
            time_remaining=300.0,
            spread_multiplier=2.0
        )

        # Second spread should be wider
        assert quote2.optimal_spread > quote1.optimal_spread
        assert (quote2.ask_price - quote2.bid_price) > (quote1.ask_price - quote1.bid_price)

    def test_dynamic_T(self):
        """Test dynamic time horizon calculation"""
        model = AvellanedaStoikov(gamma=0.1, T=300.0)

        # High volatility should reduce time horizon
        low_vol_T = model.calculate_dynamic_T(0.01, 0.02)
        high_vol_T = model.calculate_dynamic_T(0.04, 0.02)

        assert high_vol_T < low_vol_T

    def test_should_quote_neutral(self):
        """Test quoting decision with neutral inventory"""
        model = AvellanedaStoikov(max_inventory=1000.0)

        # Should quote with neutral inventory
        assert model.should_quote(0.0) is True
        assert model.should_quote(0.0, side="bid") is True
        assert model.should_quote(0.0, side="ask") is True

    def test_should_quote_max_inventory(self):
        """Test quoting decision at max inventory"""
        model = AvellanedaStoikov(max_inventory=1000.0)

        # Should not quote at max inventory
        assert model.should_quote(1000.0) is False
        assert model.should_quote(-1000.0) is False

    def test_should_quote_high_inventory(self):
        """Test quoting decision with high inventory"""
        model = AvellanedaStoikov(max_inventory=1000.0)

        # High long inventory: should not bid (would increase inventory)
        assert model.should_quote(850.0, side="bid") is False

        # But should still ask (would reduce inventory)
        assert model.should_quote(850.0, side="ask") is True

        # High short inventory: opposite
        assert model.should_quote(-850.0, side="ask") is False
        assert model.should_quote(-850.0, side="bid") is True

    def test_inventory_pressure(self):
        """Test inventory pressure calculation"""
        model = AvellanedaStoikov(max_inventory=1000.0)

        # Neutral
        assert model.get_inventory_pressure(0.0) == 0.0

        # Max long
        assert model.get_inventory_pressure(1000.0) == 1.0

        # Max short
        assert model.get_inventory_pressure(-1000.0) == -1.0

        # Half long
        assert model.get_inventory_pressure(500.0) == 0.5


class TestVolatilityEstimation:
    """Test suite for volatility estimation"""

    def test_estimate_volatility(self):
        """Test volatility estimation from price series"""
        # Generate price series with known volatility
        np.random.seed(42)
        returns = np.random.normal(0, 0.02, 100)
        prices = 1800 * np.exp(np.cumsum(returns))

        volatility = estimate_volatility(prices, window=20)

        # Should be close to 0.02
        assert volatility > 0
        assert volatility < 0.1

    def test_estimate_volatility_constant_prices(self):
        """Test volatility with constant prices"""
        prices = np.array([1800.0] * 100)

        volatility = estimate_volatility(prices)

        # Should be zero or very close
        assert volatility == pytest.approx(0.0, abs=1e-6)

    def test_estimate_volatility_insufficient_data(self):
        """Test volatility with insufficient data"""
        prices = np.array([1800.0])

        volatility = estimate_volatility(prices)

        # Should return 0.0
        assert volatility == 0.0


class TestOrderArrivalRate:
    """Test suite for order arrival rate estimation"""

    def test_estimate_order_arrival_rate(self):
        """Test order arrival rate estimation"""
        # Generate trades at 1 per second
        timestamps = np.arange(0, 100, 1.0)

        k = estimate_order_arrival_rate(timestamps, window_seconds=50.0)

        # Should be approximately 1 trade per second
        assert k == pytest.approx(1.0, rel=0.1)

    def test_estimate_order_arrival_rate_fast(self):
        """Test with fast trading"""
        # 10 trades per second
        timestamps = np.arange(0, 100, 0.1)

        k = estimate_order_arrival_rate(timestamps, window_seconds=10.0)

        # Should be approximately 10 trades per second
        assert k > 5.0

    def test_estimate_order_arrival_rate_insufficient_data(self):
        """Test with insufficient data"""
        timestamps = np.array([0.0])

        k = estimate_order_arrival_rate(timestamps)

        # Should return default
        assert k == 1.0


class TestGammaOptimization:
    """Test suite for gamma optimization"""

    def test_optimize_gamma(self):
        """Test gamma optimization"""
        np.random.seed(42)

        # Generate synthetic history
        inventory_history = np.random.normal(0, 100, 100)
        pnl_history = np.cumsum(np.random.normal(1, 10, 100))

        optimal_gamma = optimize_gamma(
            inventory_history,
            pnl_history,
            gamma_range=(0.01, 1.0),
            num_points=10
        )

        # Should be within range
        assert 0.01 <= optimal_gamma <= 1.0


class TestASQuote:
    """Test suite for ASQuote dataclass"""

    def test_asquote_creation(self):
        """Test ASQuote creation"""
        quote = ASQuote(
            mid_price=1800.0,
            reservation_price=1799.0,
            optimal_spread=2.0,
            bid_price=1798.0,
            ask_price=1800.0,
            inventory=50.0,
            inventory_skew=1.0
        )

        assert quote.mid_price == 1800.0
        assert quote.bid_price == 1798.0
        assert quote.ask_price == 1800.0


class TestMarketMakerState:
    """Test suite for MarketMakerState"""

    def test_state_creation(self):
        """Test MarketMakerState creation"""
        state = MarketMakerState(
            timestamp=1234567890.0,
            mid_price=1800.0,
            inventory=50.0,
            volatility=0.02,
            reservation_price=1799.0,
            bid_price=1798.0,
            ask_price=1800.0,
            spread=2.0,
            pnl=100.0,
            num_trades=10
        )

        assert state.mid_price == 1800.0
        assert state.inventory == 50.0
        assert state.pnl == 100.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
