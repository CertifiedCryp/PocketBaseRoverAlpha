"""
Unit tests for VPIN Calculator

Tests Bulk Volume Classification and toxicity detection.
"""

import pytest
import numpy as np
from datetime import datetime

from core.vpin import (
    VPINCalculator,
    VPINBucket,
    BulkVolumeClassifier,
    calculate_vpin_series
)


class TestVPINCalculator:
    """Test suite for VPINCalculator"""

    def test_initialization(self):
        """Test VPINCalculator initialization"""
        calc = VPINCalculator(
            bucket_volume=10000.0,
            window_size=50,
            toxicity_threshold=0.4
        )

        assert calc.bucket_volume == 10000.0
        assert calc.window_size == 50
        assert calc.toxicity_threshold == 0.4
        assert calc.current_bucket_number == 0
        assert calc.toxicity_score == 0.0

    def test_process_single_trade(self):
        """Test processing a single trade"""
        calc = VPINCalculator(bucket_volume=100.0)

        result = calc.process_trade(
            timestamp=datetime.now(),
            pair="TEST/USDC",
            volume=50.0,
            side="buy"
        )

        # Should not complete bucket yet
        assert result is None
        assert calc.current_buy_volume == 50.0
        assert calc.current_sell_volume == 0.0

    def test_complete_bucket(self):
        """Test bucket completion"""
        calc = VPINCalculator(bucket_volume=100.0)

        # Add trades to fill bucket
        calc.process_trade(datetime.now(), "TEST/USDC", 60.0, "buy")
        result = calc.process_trade(datetime.now(), "TEST/USDC", 50.0, "sell")

        # Bucket should be complete
        assert result is not None
        assert result.bucket.bucket_number == 0
        assert result.bucket.buy_volume == 60.0
        assert result.bucket.sell_volume == 50.0
        assert result.bucket.total_volume == 110.0

        # New bucket should be started
        assert calc.current_bucket_number == 1
        assert calc.current_buy_volume == 0.0

    def test_vpin_calculation(self):
        """Test VPIN value calculation"""
        calc = VPINCalculator(bucket_volume=100.0)

        # Create imbalanced bucket (80 buy, 20 sell)
        calc.process_trade(datetime.now(), "TEST/USDC", 80.0, "buy")
        result = calc.process_trade(datetime.now(), "TEST/USDC", 20.0, "sell")

        # VPIN = |80 - 20| / 100 = 0.6
        assert result.bucket.vpin == pytest.approx(0.6, rel=0.01)

    def test_balanced_bucket(self):
        """Test VPIN with balanced buy/sell"""
        calc = VPINCalculator(bucket_volume=100.0)

        # Balanced bucket (50 buy, 50 sell)
        calc.process_trade(datetime.now(), "TEST/USDC", 50.0, "buy")
        result = calc.process_trade(datetime.now(), "TEST/USDC", 50.0, "sell")

        # VPIN = |50 - 50| / 100 = 0.0
        assert result.bucket.vpin == pytest.approx(0.0, rel=0.01)

    def test_toxicity_score_ema(self):
        """Test toxicity score EMA calculation"""
        calc = VPINCalculator(bucket_volume=100.0, ema_alpha=0.5)

        # First bucket with VPIN=0.6
        calc.process_trade(datetime.now(), "TEST/USDC", 80.0, "buy")
        result1 = calc.process_trade(datetime.now(), "TEST/USDC", 20.0, "sell")

        # Toxicity should initialize to first VPIN
        assert calc.toxicity_score == pytest.approx(0.6, rel=0.01)

        # Second bucket with VPIN=0.2
        calc.process_trade(datetime.now(), "TEST/USDC", 40.0, "buy")
        result2 = calc.process_trade(datetime.now(), "TEST/USDC", 60.0, "sell")

        # EMA: 0.5 * 0.2 + 0.5 * 0.6 = 0.4
        assert calc.toxicity_score == pytest.approx(0.4, rel=0.01)

    def test_toxicity_detection(self):
        """Test toxic market detection"""
        calc = VPINCalculator(bucket_volume=100.0, toxicity_threshold=0.4)

        # Create toxic bucket (VPIN > 0.4)
        calc.process_trade(datetime.now(), "TEST/USDC", 90.0, "buy")
        result = calc.process_trade(datetime.now(), "TEST/USDC", 10.0, "sell")

        # Should be marked as toxic
        assert result.is_toxic is True

    def test_spread_multiplier(self):
        """Test spread widening multiplier"""
        calc = VPINCalculator(
            bucket_volume=100.0,
            toxicity_threshold=0.4,
            spread_multiplier_base=2.0
        )

        # Non-toxic: should return 1.0
        calc.toxicity_score = 0.3
        multiplier = calc._calculate_spread_multiplier(0.3)
        assert multiplier == 1.0

        # Toxic: should widen spreads
        calc.toxicity_score = 0.6
        multiplier = calc._calculate_spread_multiplier(0.6)
        assert multiplier > 1.0

        # Very toxic: should widen more but cap at 5.0
        calc.toxicity_score = 0.9
        multiplier = calc._calculate_spread_multiplier(0.9)
        assert multiplier > 1.0
        assert multiplier <= 5.0

    def test_rolling_window(self):
        """Test rolling window functionality"""
        calc = VPINCalculator(bucket_volume=100.0, window_size=3)

        # Fill 5 buckets
        for i in range(5):
            calc.process_trade(datetime.now(), "TEST/USDC", 60.0, "buy")
            calc.process_trade(datetime.now(), "TEST/USDC", 40.0, "sell")

        # Should only keep last 3 buckets
        assert len(calc.buckets) == 3

    def test_get_rolling_stats(self):
        """Test rolling statistics"""
        calc = VPINCalculator(bucket_volume=100.0)

        # Fill 3 buckets with different VPINs
        # Bucket 1: VPIN = 0.6
        calc.process_trade(datetime.now(), "TEST/USDC", 80.0, "buy")
        calc.process_trade(datetime.now(), "TEST/USDC", 20.0, "sell")

        # Bucket 2: VPIN = 0.2
        calc.process_trade(datetime.now(), "TEST/USDC", 40.0, "buy")
        calc.process_trade(datetime.now(), "TEST/USDC", 60.0, "sell")

        # Bucket 3: VPIN = 0.4
        calc.process_trade(datetime.now(), "TEST/USDC", 70.0, "buy")
        calc.process_trade(datetime.now(), "TEST/USDC", 30.0, "sell")

        stats = calc.get_rolling_stats()

        assert stats["bucket_count"] == 3
        assert "mean_vpin" in stats
        assert "std_vpin" in stats
        assert 0 <= stats["buy_volume_pct"] <= 1
        assert 0 <= stats["sell_volume_pct"] <= 1

    def test_reset(self):
        """Test calculator reset"""
        calc = VPINCalculator(bucket_volume=100.0)

        # Process some trades
        calc.process_trade(datetime.now(), "TEST/USDC", 80.0, "buy")
        calc.process_trade(datetime.now(), "TEST/USDC", 20.0, "sell")

        # Reset
        calc.reset()

        assert calc.current_bucket_number == 0
        assert calc.current_buy_volume == 0.0
        assert calc.current_sell_volume == 0.0
        assert len(calc.buckets) == 0
        assert calc.toxicity_score == 0.0


class TestBulkVolumeClassifier:
    """Test suite for BulkVolumeClassifier"""

    def test_classify_trades(self):
        """Test bulk volume classification"""
        trades = [
            (60.0, "buy"),
            (40.0, "sell"),
            (30.0, "buy"),
            (70.0, "sell"),
        ]

        buckets = BulkVolumeClassifier.classify_trades(trades, bucket_volume=100.0)

        # Should create 2 buckets
        assert len(buckets) == 2

        # First bucket
        assert buckets[0].bucket_number == 0
        assert buckets[0].buy_volume == 60.0
        assert buckets[0].sell_volume == 40.0

        # Second bucket
        assert buckets[1].bucket_number == 1
        assert buckets[1].buy_volume == 30.0
        assert buckets[1].sell_volume == 70.0

    def test_calculate_vpin_from_buckets(self):
        """Test VPIN calculation from buckets"""
        buckets = [
            VPINBucket(0, 80.0, 20.0, 100.0, 0.6),
            VPINBucket(1, 40.0, 60.0, 100.0, 0.2),
            VPINBucket(2, 70.0, 30.0, 100.0, 0.4),
        ]

        vpin = BulkVolumeClassifier.calculate_vpin_from_buckets(buckets)

        # VPIN = (60 + 20 + 40) / 300 = 0.4
        assert vpin == pytest.approx(0.4, rel=0.01)

    def test_empty_buckets(self):
        """Test with empty bucket list"""
        vpin = BulkVolumeClassifier.calculate_vpin_from_buckets([])
        assert vpin == 0.0


class TestVPINSeries:
    """Test suite for batch VPIN calculation"""

    def test_calculate_vpin_series(self):
        """Test VPIN series calculation"""
        # Create sample trade data
        volumes = np.array([60, 40, 30, 70, 50, 50])
        sides = np.array([1, -1, 1, -1, 1, -1])  # 1=buy, -1=sell

        vpins = calculate_vpin_series(
            volumes,
            sides,
            bucket_volume=100.0,
            window_size=2
        )

        # Should have created 2 buckets
        assert len(vpins) == 2

        # All VPIN values should be between 0 and 1
        assert np.all(vpins >= 0)
        assert np.all(vpins <= 1)

    def test_all_buy_volume(self):
        """Test with all buy volume"""
        volumes = np.array([50, 50, 50, 50])
        sides = np.array([1, 1, 1, 1])  # All buys

        vpins = calculate_vpin_series(
            volumes,
            sides,
            bucket_volume=100.0,
            window_size=1
        )

        # VPIN should be 1.0 (maximum imbalance)
        assert np.all(vpins == pytest.approx(1.0, rel=0.01))

    def test_balanced_volume(self):
        """Test with balanced buy/sell"""
        volumes = np.array([25, 25, 25, 25])
        sides = np.array([1, -1, 1, -1])  # Alternating

        vpins = calculate_vpin_series(
            volumes,
            sides,
            bucket_volume=50.0,
            window_size=1
        )

        # VPIN should be 0.0 (perfectly balanced)
        assert np.all(vpins == pytest.approx(0.0, rel=0.01))


class TestVPINBucket:
    """Test suite for VPINBucket dataclass"""

    def test_volume_imbalance(self):
        """Test volume imbalance calculation"""
        bucket = VPINBucket(
            bucket_number=0,
            buy_volume=80.0,
            sell_volume=20.0,
            total_volume=100.0,
            vpin=0.6
        )

        # Imbalance = (80 - 20) / 100 = 0.6
        assert bucket.volume_imbalance == pytest.approx(0.6, rel=0.01)

    def test_zero_volume(self):
        """Test with zero volume"""
        bucket = VPINBucket(
            bucket_number=0,
            buy_volume=0.0,
            sell_volume=0.0,
            total_volume=0.0,
            vpin=0.0
        )

        assert bucket.volume_imbalance == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
