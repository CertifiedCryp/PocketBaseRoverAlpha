"""
Avellaneda-Stoikov Market Making Model

Implements the continuous-time market making model from:
"High-frequency trading in a limit order book" by Avellaneda & Stoikov (2008)

Calculates optimal reservation price and bid/ask spreads based on:
- Current inventory position
- Risk aversion parameter (gamma)
- Volatility (sigma)
- Time horizon (T)
- Order arrival intensity (k)

RTK Metaphor: This is our positioning algorithm - calculating optimal "coordinates"
(bid/ask prices) based on current position (inventory) and uncertainty (volatility).
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
import math


@dataclass
class ASQuote:
    """Avellaneda-Stoikov quote result"""
    mid_price: float
    reservation_price: float
    optimal_spread: float
    bid_price: float
    ask_price: float
    inventory: float
    inventory_skew: float  # How much inventory shifts the reservation price


class AvellanedaStoikov:
    """
    Avellaneda-Stoikov market making model.

    Core Formulas:
    1. Reservation Price: r = s - q * ³ * Ã² * (T - t)
    2. Optimal Spread: ´ = ³ * Ã² * (T - t) + (2/³) * ln(1 + ³/k)
    3. Bid/Ask: bid = r - ´/2, ask = r + ´/2

    Where:
    - s = current mid price
    - q = inventory (signed, positive = long, negative = short)
    - ³ = risk aversion parameter
    - Ã = volatility
    - T - t = time remaining until horizon
    - k = order arrival intensity

    RTK Precision Positioning: Calculate optimal quote placement based on
    market conditions and current position.
    """

    def __init__(
        self,
        gamma: float = 0.1,
        k: float = 1.5,
        T: float = 300.0,
        max_inventory: float = 1000.0,
        min_spread: float = 0.0001,
        max_spread: float = 0.1
    ):
        """
        Initialize Avellaneda-Stoikov model.

        Args:
            gamma: Risk aversion parameter (higher = more risk averse)
            k: Order arrival intensity (orders per unit time)
            T: Time horizon in seconds (default: 5 minutes)
            max_inventory: Maximum allowed inventory (absolute value)
            min_spread: Minimum spread (as fraction of price)
            max_spread: Maximum spread (as fraction of price)
        """
        # Validate parameters
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        if k <= 0:
            raise ValueError("k must be positive")
        if T <= 0:
            raise ValueError("T must be positive")
        if max_inventory <= 0:
            raise ValueError("max_inventory must be positive")

        self.gamma = gamma
        self.k = k
        self.T = T
        self.max_inventory = max_inventory
        self.min_spread = min_spread
        self.max_spread = max_spread

    def calculate_reservation_price(
        self,
        mid_price: float,
        inventory: float,
        volatility: float,
        time_remaining: Optional[float] = None
    ) -> float:
        """
        Calculate reservation price (indifference price).

        The reservation price is the price at which the market maker is
        indifferent between holding and not holding the asset. It accounts
        for inventory risk.

        Formula: r = s - q * ³ * Ã² * (T - t)

        Args:
            mid_price: Current mid market price
            inventory: Current inventory (signed)
            volatility: Volatility (sigma)
            time_remaining: Time remaining until horizon (uses T if None)

        Returns:
            Reservation price

        RTK: This is our "corrected position" accounting for inventory drift.
        """
        if time_remaining is None:
            time_remaining = self.T

        # Clamp inventory to limits
        inventory = np.clip(inventory, -self.max_inventory, self.max_inventory)

        # Calculate inventory adjustment
        inventory_adjustment = inventory * self.gamma * (volatility ** 2) * time_remaining

        # Reservation price
        reservation_price = mid_price - inventory_adjustment

        return reservation_price

    def calculate_optimal_spread(
        self,
        volatility: float,
        time_remaining: Optional[float] = None
    ) -> float:
        """
        Calculate optimal bid-ask spread.

        The optimal spread balances the trade-off between:
        1. Inventory risk (wider spreads for higher volatility/time remaining)
        2. Adverse selection risk (compensated by the logarithmic term)

        Formula: ´ = ³ * Ã² * (T - t) + (2/³) * ln(1 + ³/k)

        Args:
            volatility: Volatility (sigma)
            time_remaining: Time remaining until horizon (uses T if None)

        Returns:
            Optimal half-spread

        RTK: Spread represents our positioning uncertainty - wider when
        signal quality is poor (high volatility).
        """
        if time_remaining is None:
            time_remaining = self.T

        # Inventory risk component
        inventory_risk_term = self.gamma * (volatility ** 2) * time_remaining

        # Adverse selection component
        adverse_selection_term = (2 / self.gamma) * math.log(1 + self.gamma / self.k)

        # Total optimal spread
        spread = inventory_risk_term + adverse_selection_term

        return spread

    def generate_quotes(
        self,
        mid_price: float,
        inventory: float,
        volatility: float,
        time_remaining: Optional[float] = None,
        spread_multiplier: float = 1.0
    ) -> ASQuote:
        """
        Generate bid and ask quotes.

        Args:
            mid_price: Current mid market price
            inventory: Current inventory (signed)
            volatility: Volatility (sigma)
            time_remaining: Time remaining until horizon (uses T if None)
            spread_multiplier: Multiplier for spread (e.g., from VPIN)

        Returns:
            ASQuote with bid/ask prices

        RTK Precision: Generate optimal bid/ask coordinates based on
        current market conditions and position.
        """
        if time_remaining is None:
            time_remaining = self.T

        # Calculate reservation price
        reservation_price = self.calculate_reservation_price(
            mid_price, inventory, volatility, time_remaining
        )

        # Calculate optimal spread
        optimal_spread = self.calculate_optimal_spread(volatility, time_remaining)

        # Apply spread multiplier (e.g., for VPIN adjustment)
        adjusted_spread = optimal_spread * spread_multiplier

        # Clamp spread to reasonable bounds (as fraction of price)
        min_spread_abs = mid_price * self.min_spread
        max_spread_abs = mid_price * self.max_spread
        adjusted_spread = np.clip(adjusted_spread, min_spread_abs, max_spread_abs)

        # Calculate bid and ask
        half_spread = adjusted_spread / 2
        bid_price = reservation_price - half_spread
        ask_price = reservation_price + half_spread

        # Calculate inventory skew (how much inventory affects reservation price)
        inventory_skew = mid_price - reservation_price

        return ASQuote(
            mid_price=mid_price,
            reservation_price=reservation_price,
            optimal_spread=adjusted_spread,
            bid_price=bid_price,
            ask_price=ask_price,
            inventory=inventory,
            inventory_skew=inventory_skew
        )

    def calculate_dynamic_T(
        self,
        current_volatility: float,
        historical_volatility: float,
        base_T: Optional[float] = None
    ) -> float:
        """
        Calculate dynamic time horizon based on volatility regime.

        In high volatility, use shorter horizon (more reactive).
        In low volatility, use longer horizon (more patient).

        Args:
            current_volatility: Current realized volatility
            historical_volatility: Historical average volatility
            base_T: Base time horizon (uses self.T if None)

        Returns:
            Adjusted time horizon

        RTK: Adjust time horizon based on signal quality (volatility regime).
        """
        if base_T is None:
            base_T = self.T

        if historical_volatility == 0:
            return base_T

        # Ratio of current to historical volatility
        vol_ratio = current_volatility / historical_volatility

        # Inverse relationship: high volatility ’ shorter horizon
        adjusted_T = base_T / vol_ratio

        # Clamp to reasonable range (e.g., 1 minute to 30 minutes)
        adjusted_T = np.clip(adjusted_T, 60.0, 1800.0)

        return adjusted_T

    def should_quote(
        self,
        inventory: float,
        side: Optional[str] = None
    ) -> bool:
        """
        Determine if market maker should quote on given side.

        Implements inventory limits to prevent excessive risk.

        Args:
            inventory: Current inventory (signed)
            side: "bid" or "ask" (None = both sides)

        Returns:
            True if should quote, False otherwise
        """
        abs_inventory = abs(inventory)

        # Hard limit: don't quote if at max inventory
        if abs_inventory >= self.max_inventory:
            return False

        # Soft limit: only quote on side that reduces inventory
        if side == "bid" and inventory > self.max_inventory * 0.8:
            # Long inventory, don't add more via bids
            return False

        if side == "ask" and inventory < -self.max_inventory * 0.8:
            # Short inventory, don't add more via asks
            return False

        return True

    def get_inventory_pressure(self, inventory: float) -> float:
        """
        Get inventory pressure as percentage of max.

        Args:
            inventory: Current inventory (signed)

        Returns:
            Inventory pressure [-1, 1] where:
            -1 = max short, 0 = neutral, 1 = max long
        """
        return np.clip(inventory / self.max_inventory, -1.0, 1.0)

    def __repr__(self) -> str:
        """String representation"""
        return (
            f"AvellanedaStoikov("
            f"gamma={self.gamma}, "
            f"k={self.k}, "
            f"T={self.T}, "
            f"max_inventory={self.max_inventory}"
            f")"
        )


def estimate_volatility(
    prices: np.ndarray,
    window: int = 20,
    annualization_factor: float = 1.0
) -> float:
    """
    Estimate volatility from price series.

    Uses log returns and standard deviation.

    Args:
        prices: Array of prices
        window: Lookback window
        annualization_factor: Factor to annualize volatility
                             (e.g., sqrt(periods_per_year))

    Returns:
        Estimated volatility (sigma)
    """
    if len(prices) < 2:
        return 0.0

    # Use last N prices
    recent_prices = prices[-window:]

    # Calculate log returns
    log_returns = np.log(recent_prices[1:] / recent_prices[:-1])

    # Calculate standard deviation
    volatility = np.std(log_returns) * annualization_factor

    return volatility


def estimate_order_arrival_rate(
    trade_timestamps: np.ndarray,
    window_seconds: float = 300.0
) -> float:
    """
    Estimate order arrival intensity (k) from trade data.

    Args:
        trade_timestamps: Array of trade timestamps (Unix time)
        window_seconds: Time window for estimation

    Returns:
        Estimated k (orders per second)
    """
    if len(trade_timestamps) < 2:
        return 1.0

    # Get recent trades within window
    cutoff_time = trade_timestamps[-1] - window_seconds
    recent_timestamps = trade_timestamps[trade_timestamps >= cutoff_time]

    # Calculate arrival rate
    num_trades = len(recent_timestamps)
    time_span = recent_timestamps[-1] - recent_timestamps[0]

    if time_span == 0:
        return 1.0

    arrival_rate = num_trades / time_span

    return max(arrival_rate, 0.1)  # Minimum rate to avoid division by zero


def optimize_gamma(
    inventory_history: np.ndarray,
    pnl_history: np.ndarray,
    gamma_range: Tuple[float, float] = (0.01, 1.0),
    num_points: int = 20
) -> float:
    """
    Optimize risk aversion parameter (gamma) based on historical performance.

    Searches for gamma that maximizes Sharpe ratio of PnL while
    keeping inventory risk under control.

    Args:
        inventory_history: Historical inventory series
        pnl_history: Historical PnL series
        gamma_range: Range of gamma values to search
        num_points: Number of points to evaluate

    Returns:
        Optimal gamma value
    """
    # Generate candidate gamma values
    gammas = np.linspace(gamma_range[0], gamma_range[1], num_points)

    best_score = -np.inf
    best_gamma = gamma_range[0]

    for gamma in gammas:
        # Calculate Sharpe ratio
        pnl_returns = np.diff(pnl_history) / (np.abs(pnl_history[:-1]) + 1)
        sharpe = np.mean(pnl_returns) / (np.std(pnl_returns) + 1e-6)

        # Penalize high inventory volatility
        inventory_vol = np.std(inventory_history)
        penalty = inventory_vol * gamma

        # Score = Sharpe - inventory risk penalty
        score = sharpe - penalty

        if score > best_score:
            best_score = score
            best_gamma = gamma

    return best_gamma


# Utility class for tracking market making state
@dataclass
class MarketMakerState:
    """Market maker state tracking"""
    timestamp: float
    mid_price: float
    inventory: float
    volatility: float
    reservation_price: float
    bid_price: float
    ask_price: float
    spread: float
    pnl: float = 0.0
    num_trades: int = 0
