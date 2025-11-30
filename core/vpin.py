"""
VPIN (Volume-Synchronized Probability of Informed Trading) Calculator

Implements Bulk Volume Classification (BVC) algorithm per Easley/López de Prado/O'Hara.
Used to detect toxic order flow and adjust market making spreads accordingly.

RTK Metaphor: VPIN acts as a signal quality indicator, like measuring GPS signal strength
and multipath interference to determine positioning accuracy.
"""

import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass
from collections import deque
from datetime import datetime


@dataclass
class VPINBucket:
    """Single volume bucket for VPIN calculation"""
    bucket_number: int
    buy_volume: float
    sell_volume: float
    total_volume: float
    vpin: float  # |buy - sell| / total

    @property
    def volume_imbalance(self) -> float:
        """Calculate volume imbalance"""
        if self.total_volume == 0:
            return 0.0
        return (self.buy_volume - self.sell_volume) / self.total_volume


@dataclass
class VPINResult:
    """VPIN calculation result"""
    timestamp: datetime
    pair: str
    bucket_number: int
    bucket: VPINBucket
    toxicity_score: float  # EMA of VPIN
    is_toxic: bool
    spread_multiplier: float  # How much to widen spreads


class VPINCalculator:
    """
    VPIN Calculator using Bulk Volume Classification.

    The VPIN metric measures the probability of informed trading by analyzing
    the balance of buying and selling volume in fixed-volume buckets.

    Algorithm:
    1. Accumulate trades into buckets of fixed volume (e.g., 10,000 units)
    2. For each bucket, classify volume as buy or sell
    3. Calculate VPIN = |V_buy - V_sell| / V_total
    4. Maintain rolling window of VPIN values
    5. Calculate toxicity score as EMA of recent VPIN values
    6. Widen spreads when toxicity score exceeds threshold

    RTK Signal Quality: High VPIN = poor signal quality = widen spreads
    """

    def __init__(
        self,
        bucket_volume: float = 10000.0,
        window_size: int = 50,
        toxicity_threshold: float = 0.4,
        ema_alpha: float = 0.1,
        spread_multiplier_base: float = 2.0
    ):
        """
        Initialize VPIN calculator.

        Args:
            bucket_volume: Fixed volume per bucket (e.g., 10,000 units)
            window_size: Number of buckets to use for rolling window
            toxicity_threshold: VPIN threshold above which market is "toxic"
            ema_alpha: Alpha parameter for EMA toxicity score (0-1)
            spread_multiplier_base: Base multiplier for spread widening
        """
        self.bucket_volume = bucket_volume
        self.window_size = window_size
        self.toxicity_threshold = toxicity_threshold
        self.ema_alpha = ema_alpha
        self.spread_multiplier_base = spread_multiplier_base

        # Current bucket state
        self.current_bucket_number = 0
        self.current_buy_volume = 0.0
        self.current_sell_volume = 0.0
        self.current_total_volume = 0.0

        # Historical buckets (rolling window)
        self.buckets: deque[VPINBucket] = deque(maxlen=window_size)

        # Toxicity score (EMA of VPIN)
        self.toxicity_score = 0.0

        # Last timestamp processed
        self.last_timestamp: Optional[datetime] = None

    def process_trade(
        self,
        timestamp: datetime,
        pair: str,
        volume: float,
        side: str
    ) -> Optional[VPINResult]:
        """
        Process a single trade and update VPIN.

        Args:
            timestamp: Trade timestamp
            pair: Trading pair
            volume: Trade volume
            side: "buy" or "sell"

        Returns:
            VPINResult if bucket completed, None otherwise
        """
        self.last_timestamp = timestamp

        # Classify trade as buy or sell
        if side.lower() == "buy":
            self.current_buy_volume += volume
        else:
            self.current_sell_volume += volume

        self.current_total_volume += volume

        # Check if bucket is full
        if self.current_total_volume >= self.bucket_volume:
            return self._complete_bucket(timestamp, pair)

        return None

    def _complete_bucket(
        self,
        timestamp: datetime,
        pair: str
    ) -> VPINResult:
        """
        Complete current bucket and calculate VPIN.

        Args:
            timestamp: Completion timestamp
            pair: Trading pair

        Returns:
            VPINResult with calculated metrics
        """
        # Calculate bucket VPIN
        if self.current_total_volume > 0:
            vpin = abs(self.current_buy_volume - self.current_sell_volume) / self.current_total_volume
        else:
            vpin = 0.0

        # Create bucket
        bucket = VPINBucket(
            bucket_number=self.current_bucket_number,
            buy_volume=self.current_buy_volume,
            sell_volume=self.current_sell_volume,
            total_volume=self.current_total_volume,
            vpin=vpin
        )

        # Add to rolling window
        self.buckets.append(bucket)

        # Update toxicity score (EMA)
        if self.toxicity_score == 0.0:
            # Initialize with first VPIN value
            self.toxicity_score = vpin
        else:
            # EMA update
            self.toxicity_score = (
                self.ema_alpha * vpin +
                (1 - self.ema_alpha) * self.toxicity_score
            )

        # Determine if toxic
        is_toxic = self.toxicity_score > self.toxicity_threshold

        # Calculate spread multiplier
        spread_multiplier = self._calculate_spread_multiplier(self.toxicity_score)

        # Create result
        result = VPINResult(
            timestamp=timestamp,
            pair=pair,
            bucket_number=self.current_bucket_number,
            bucket=bucket,
            toxicity_score=self.toxicity_score,
            is_toxic=is_toxic,
            spread_multiplier=spread_multiplier
        )

        # Reset current bucket
        self.current_bucket_number += 1
        self.current_buy_volume = 0.0
        self.current_sell_volume = 0.0
        self.current_total_volume = 0.0

        return result

    def _calculate_spread_multiplier(self, toxicity: float) -> float:
        """
        Calculate spread multiplier based on toxicity score.

        RTK Signal Quality: Poor signal quality ’ wider uncertainty ’ larger spreads

        Args:
            toxicity: Current toxicity score

        Returns:
            Spread multiplier (1.0 = no adjustment, >1.0 = widen spreads)
        """
        if toxicity <= self.toxicity_threshold:
            return 1.0

        # Linear increase above threshold
        excess = toxicity - self.toxicity_threshold
        multiplier = 1.0 + (excess * self.spread_multiplier_base)

        # Cap at reasonable maximum (e.g., 5x)
        return min(multiplier, 5.0)

    def get_rolling_vpin(self) -> float:
        """
        Get average VPIN over rolling window.

        Returns:
            Average VPIN from recent buckets
        """
        if not self.buckets:
            return 0.0

        vpins = [bucket.vpin for bucket in self.buckets]
        return np.mean(vpins)

    def get_rolling_stats(self) -> dict:
        """
        Get comprehensive statistics from rolling window.

        Returns:
            Dictionary with VPIN statistics
        """
        if not self.buckets:
            return {
                "mean_vpin": 0.0,
                "std_vpin": 0.0,
                "min_vpin": 0.0,
                "max_vpin": 0.0,
                "current_toxicity": 0.0,
                "is_toxic": False,
                "bucket_count": 0
            }

        vpins = np.array([bucket.vpin for bucket in self.buckets])

        return {
            "mean_vpin": float(np.mean(vpins)),
            "std_vpin": float(np.std(vpins)),
            "min_vpin": float(np.min(vpins)),
            "max_vpin": float(np.max(vpins)),
            "current_toxicity": self.toxicity_score,
            "is_toxic": self.toxicity_score > self.toxicity_threshold,
            "bucket_count": len(self.buckets),
            "buy_volume_pct": self._calculate_buy_volume_pct(),
            "sell_volume_pct": self._calculate_sell_volume_pct()
        }

    def _calculate_buy_volume_pct(self) -> float:
        """Calculate percentage of buy volume in window"""
        if not self.buckets:
            return 0.5

        total_buy = sum(b.buy_volume for b in self.buckets)
        total_volume = sum(b.total_volume for b in self.buckets)

        if total_volume == 0:
            return 0.5

        return total_buy / total_volume

    def _calculate_sell_volume_pct(self) -> float:
        """Calculate percentage of sell volume in window"""
        return 1.0 - self._calculate_buy_volume_pct()

    def get_bucket_history(self, n: int = 10) -> List[VPINBucket]:
        """
        Get recent bucket history.

        Args:
            n: Number of recent buckets to return

        Returns:
            List of recent VPINBucket objects
        """
        return list(self.buckets)[-n:]

    def reset(self):
        """Reset calculator state"""
        self.current_bucket_number = 0
        self.current_buy_volume = 0.0
        self.current_sell_volume = 0.0
        self.current_total_volume = 0.0
        self.buckets.clear()
        self.toxicity_score = 0.0
        self.last_timestamp = None

    def __repr__(self) -> str:
        """String representation"""
        return (
            f"VPINCalculator("
            f"bucket_volume={self.bucket_volume}, "
            f"window_size={self.window_size}, "
            f"toxicity_threshold={self.toxicity_threshold}, "
            f"current_toxicity={self.toxicity_score:.3f}, "
            f"buckets_filled={len(self.buckets)}"
            f")"
        )


class BulkVolumeClassifier:
    """
    Bulk Volume Classification (BVC) implementation.

    Classifies trades into buckets based on fixed volume thresholds.
    This is the core algorithm behind VPIN.
    """

    @staticmethod
    def classify_trades(
        trades: List[Tuple[float, str]],
        bucket_volume: float
    ) -> List[VPINBucket]:
        """
        Classify list of trades into volume buckets.

        Args:
            trades: List of (volume, side) tuples
            bucket_volume: Target volume per bucket

        Returns:
            List of VPINBucket objects
        """
        buckets = []
        current_bucket_num = 0
        current_buy = 0.0
        current_sell = 0.0
        current_total = 0.0

        for volume, side in trades:
            if side.lower() == "buy":
                current_buy += volume
            else:
                current_sell += volume

            current_total += volume

            # Check if bucket is complete
            if current_total >= bucket_volume:
                vpin = abs(current_buy - current_sell) / current_total if current_total > 0 else 0.0

                bucket = VPINBucket(
                    bucket_number=current_bucket_num,
                    buy_volume=current_buy,
                    sell_volume=current_sell,
                    total_volume=current_total,
                    vpin=vpin
                )

                buckets.append(bucket)

                # Reset for next bucket
                current_bucket_num += 1
                current_buy = 0.0
                current_sell = 0.0
                current_total = 0.0

        return buckets

    @staticmethod
    def calculate_vpin_from_buckets(
        buckets: List[VPINBucket],
        window_size: Optional[int] = None
    ) -> float:
        """
        Calculate VPIN from list of buckets.

        Args:
            buckets: List of VPINBucket objects
            window_size: Number of recent buckets to use (None = all)

        Returns:
            VPIN value (0-1)
        """
        if not buckets:
            return 0.0

        # Use last N buckets if window size specified
        if window_size:
            buckets = buckets[-window_size:]

        # Calculate total volume imbalance
        total_imbalance = sum(abs(b.buy_volume - b.sell_volume) for b in buckets)
        total_volume = sum(b.total_volume for b in buckets)

        if total_volume == 0:
            return 0.0

        return total_imbalance / total_volume


# Utility function for batch VPIN calculation
def calculate_vpin_series(
    volumes: np.ndarray,
    sides: np.ndarray,
    bucket_volume: float = 10000.0,
    window_size: int = 50
) -> np.ndarray:
    """
    Calculate VPIN series for array of trades.

    Args:
        volumes: Array of trade volumes
        sides: Array of trade sides (1=buy, -1=sell)
        bucket_volume: Volume per bucket
        window_size: Rolling window size

    Returns:
        Array of VPIN values (one per completed bucket)
    """
    # Convert sides to buy/sell volumes
    buy_volumes = np.where(sides > 0, volumes, 0)
    sell_volumes = np.where(sides < 0, volumes, 0)

    # Accumulate into buckets
    buckets = []
    current_bucket_num = 0
    current_buy = 0.0
    current_sell = 0.0
    current_total = 0.0

    for i in range(len(volumes)):
        current_buy += buy_volumes[i]
        current_sell += sell_volumes[i]
        current_total += volumes[i]

        if current_total >= bucket_volume:
            vpin = abs(current_buy - current_sell) / current_total if current_total > 0 else 0.0

            bucket = VPINBucket(
                bucket_number=current_bucket_num,
                buy_volume=current_buy,
                sell_volume=current_sell,
                total_volume=current_total,
                vpin=vpin
            )

            buckets.append(bucket)

            current_bucket_num += 1
            current_buy = 0.0
            current_sell = 0.0
            current_total = 0.0

    # Calculate rolling VPIN
    vpins = []
    for i in range(len(buckets)):
        start_idx = max(0, i - window_size + 1)
        window_buckets = buckets[start_idx:i + 1]

        total_imbalance = sum(abs(b.buy_volume - b.sell_volume) for b in window_buckets)
        total_volume = sum(b.total_volume for b in window_buckets)

        vpin = total_imbalance / total_volume if total_volume > 0 else 0.0
        vpins.append(vpin)

    return np.array(vpins)
