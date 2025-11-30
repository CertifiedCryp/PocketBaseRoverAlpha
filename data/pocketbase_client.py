"""
PocketBase Client for RTK Market Making System

Provides CRUD operations and WebSocket subscriptions for all collections.
RTK Metaphor: This is the data layer connecting to our Base Station (PocketBase).
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import requests
import json
from dataclasses import dataclass, asdict
import time


@dataclass
class Trade:
    """Trade record from DEX"""
    timestamp: datetime
    block_number: int
    pair: str
    price: float
    amount_base: float
    amount_quote: float
    side: str  # "buy" or "sell"
    tx_hash: str
    source: str = "nansen"


@dataclass
class OrderbookSnapshot:
    """Point-in-time orderbook state"""
    timestamp: datetime
    block_number: int
    pair: str
    current_price: float
    current_tick: int
    bids: List[Dict[str, float]]  # [{price, liquidity, depth}, ...]
    asks: List[Dict[str, float]]
    total_bid_liquidity: float
    total_ask_liquidity: float
    bid_ask_imbalance: float
    spread_bps: float


@dataclass
class VPINReading:
    """VPIN toxicity reading"""
    timestamp: datetime
    pair: str
    bucket_number: int
    bucket_volume: float
    buy_volume: float
    sell_volume: float
    vpin: float
    toxicity_score: float
    is_toxic: bool
    window_size: int


@dataclass
class MomentumSignal:
    """Momentum and regime detection signal"""
    timestamp: datetime
    pair: str
    timeframe: str
    returns: Dict[str, float]
    ema_fast: float
    ema_slow: float
    momentum_score: float
    realized_volatility: float
    volatility_regime: str
    bid_pressure: float
    ask_pressure: float


@dataclass
class RTKSignal:
    """RTK validation layer signal with multi-source fusion"""
    timestamp: datetime
    pair: str
    # Base station reference prices
    ref_price_dex: float
    ref_price_cex: Optional[float]
    ref_price_oracle: Optional[float]
    ref_price_weighted: float
    # Constellation validation
    constellation_count: int
    constellation_quality: float
    # Anti-spoofing
    spoofing_detected: bool
    spoofing_confidence: float
    spoofing_reason: str
    # Signal fusion output
    as_reservation_price: float
    vpin_adjustment: float
    momentum_bias: float
    final_mid: float


@dataclass
class StrategyQuote:
    """Generated bid/ask quote from A-S engine"""
    timestamp: datetime
    pair: str
    inventory: float
    gamma: float
    sigma: float
    T_minus_t: float
    reservation_price: float
    optimal_spread: float
    bid_price: float
    ask_price: float
    vpin_spread_multiplier: float
    momentum_skew: float
    should_quote: bool


class PocketBaseClient:
    """
    PocketBase client for RTK market making system.

    RTK Base Station: Centralized data repository for all signals and trades.
    """

    def __init__(self, url: str, email: str = None, password: str = None):
        """
        Initialize PocketBase client.

        Args:
            url: PocketBase server URL (e.g., http://localhost:8090)
            email: Admin email for authentication
            password: Admin password for authentication
        """
        self.url = url.rstrip('/')
        self.email = email
        self.password = password
        self.token = None
        self.token_expires = 0

        if email and password:
            self.authenticate()

    def authenticate(self) -> bool:
        """
        Authenticate with PocketBase admin credentials.

        Returns:
            True if authentication successful
        """
        try:
            response = requests.post(
                f"{self.url}/api/admins/auth-with-password",
                json={"identity": self.email, "password": self.password},
                timeout=10
            )
            response.raise_for_status()

            data = response.json()
            self.token = data.get('token')
            # Token typically expires in 2 hours, refresh before then
            self.token_expires = time.time() + 7000

            return True
        except requests.exceptions.RequestException as e:
            print(f"Authentication failed: {e}")
            return False

    def _ensure_authenticated(self):
        """Ensure we have a valid token, re-authenticate if needed"""
        if self.email and self.password:
            if not self.token or time.time() >= self.token_expires:
                self.authenticate()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for authenticated requests"""
        self._ensure_authenticated()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _datetime_to_str(self, dt: datetime) -> str:
        """Convert datetime to PocketBase format"""
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "Z"

    def _dataclass_to_dict(self, obj: Any) -> Dict[str, Any]:
        """Convert dataclass to dict with proper datetime formatting"""
        d = asdict(obj)
        for key, value in d.items():
            if isinstance(value, datetime):
                d[key] = self._datetime_to_str(value)
        return d

    # ========== CRUD Operations for 'trades' collection ==========

    def create_trade(self, trade: Trade) -> Optional[str]:
        """
        Create a trade record.

        Args:
            trade: Trade dataclass instance

        Returns:
            Record ID if successful, None otherwise
        """
        try:
            data = self._dataclass_to_dict(trade)
            response = requests.post(
                f"{self.url}/api/collections/trades/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create trade: {e}")
            return None

    def query_trades(
        self,
        pair: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Query trades with filters.

        Args:
            pair: Filter by trading pair
            start_time: Filter by start timestamp
            end_time: Filter by end timestamp
            limit: Maximum records to return
            offset: Pagination offset

        Returns:
            List of trade records
        """
        try:
            filters = []
            if pair:
                filters.append(f"pair='{pair}'")
            if start_time:
                filters.append(f"timestamp>='{self._datetime_to_str(start_time)}'")
            if end_time:
                filters.append(f"timestamp<='{self._datetime_to_str(end_time)}'")

            filter_str = " && ".join(filters) if filters else ""

            params = {
                "filter": filter_str,
                "sort": "-timestamp",
                "perPage": limit,
                "page": (offset // limit) + 1
            }

            response = requests.get(
                f"{self.url}/api/collections/trades/records",
                params=params,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('items', [])
        except requests.exceptions.RequestException as e:
            print(f"Failed to query trades: {e}")
            return []

    def batch_create_trades(self, trades: List[Trade], batch_size: int = 100) -> int:
        """
        Batch create trades for efficient import.

        Args:
            trades: List of Trade instances
            batch_size: Number of records per batch

        Returns:
            Number of successfully created trades
        """
        created = 0
        for i in range(0, len(trades), batch_size):
            batch = trades[i:i + batch_size]
            for trade in batch:
                if self.create_trade(trade):
                    created += 1

            if (i + batch_size) % 1000 == 0:
                print(f"Imported {i + batch_size}/{len(trades)} trades...")

        return created

    # ========== CRUD Operations for 'orderbook_snapshots' collection ==========

    def create_orderbook_snapshot(self, snapshot: OrderbookSnapshot) -> Optional[str]:
        """Create an orderbook snapshot record"""
        try:
            data = self._dataclass_to_dict(snapshot)
            response = requests.post(
                f"{self.url}/api/collections/orderbook_snapshots/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create orderbook snapshot: {e}")
            return None

    def query_orderbook_snapshots(
        self,
        pair: Optional[str] = None,
        start_time: Optional[datetime] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Query orderbook snapshots"""
        try:
            filters = []
            if pair:
                filters.append(f"pair='{pair}'")
            if start_time:
                filters.append(f"timestamp>='{self._datetime_to_str(start_time)}'")

            filter_str = " && ".join(filters) if filters else ""

            params = {
                "filter": filter_str,
                "sort": "-timestamp",
                "perPage": limit
            }

            response = requests.get(
                f"{self.url}/api/collections/orderbook_snapshots/records",
                params=params,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('items', [])
        except requests.exceptions.RequestException as e:
            print(f"Failed to query orderbook snapshots: {e}")
            return []

    # ========== CRUD Operations for 'vpin_readings' collection ==========

    def create_vpin_reading(self, vpin: VPINReading) -> Optional[str]:
        """Create a VPIN reading record"""
        try:
            data = self._dataclass_to_dict(vpin)
            response = requests.post(
                f"{self.url}/api/collections/vpin_readings/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create VPIN reading: {e}")
            return None

    def query_vpin_readings(
        self,
        pair: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Query VPIN readings"""
        try:
            filter_str = f"pair='{pair}'" if pair else ""

            params = {
                "filter": filter_str,
                "sort": "-bucket_number",
                "perPage": limit
            }

            response = requests.get(
                f"{self.url}/api/collections/vpin_readings/records",
                params=params,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('items', [])
        except requests.exceptions.RequestException as e:
            print(f"Failed to query VPIN readings: {e}")
            return []

    # ========== CRUD Operations for 'momentum_signals' collection ==========

    def create_momentum_signal(self, signal: MomentumSignal) -> Optional[str]:
        """Create a momentum signal record"""
        try:
            data = self._dataclass_to_dict(signal)
            response = requests.post(
                f"{self.url}/api/collections/momentum_signals/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create momentum signal: {e}")
            return None

    # ========== CRUD Operations for 'rtk_signals' collection ==========

    def create_rtk_signal(self, signal: RTKSignal) -> Optional[str]:
        """
        Create an RTK signal record.

        RTK Multi-Constellation: Store validated multi-source signals.
        """
        try:
            data = self._dataclass_to_dict(signal)
            response = requests.post(
                f"{self.url}/api/collections/rtk_signals/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create RTK signal: {e}")
            return None

    # ========== CRUD Operations for 'strategy_quotes' collection ==========

    def create_strategy_quote(self, quote: StrategyQuote) -> Optional[str]:
        """
        Create a strategy quote record.

        RTK Precision Positioning: Store optimal bid/ask quotes.
        """
        try:
            data = self._dataclass_to_dict(quote)
            response = requests.post(
                f"{self.url}/api/collections/strategy_quotes/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create strategy quote: {e}")
            return None

    # ========== Backtest Operations ==========

    def create_backtest_run(
        self,
        pair: str,
        start_time: datetime,
        end_time: datetime,
        initial_capital: float,
        final_capital: float,
        params: Dict[str, Any],
        total_trades: int,
        winning_trades: int,
        win_rate: float,
        sharpe_ratio: float,
        max_drawdown: float,
        total_pnl: float
    ) -> Optional[str]:
        """Create a backtest run record"""
        try:
            data = {
                "pair": pair,
                "start_time": self._datetime_to_str(start_time),
                "end_time": self._datetime_to_str(end_time),
                "initial_capital": initial_capital,
                "final_capital": final_capital,
                "params": params,
                "total_trades": total_trades,
                "winning_trades": winning_trades,
                "win_rate": win_rate,
                "sharpe_ratio": sharpe_ratio,
                "max_drawdown": max_drawdown,
                "total_pnl": total_pnl
            }

            response = requests.post(
                f"{self.url}/api/collections/backtest_runs/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create backtest run: {e}")
            return None

    def create_backtest_trade(
        self,
        run_id: str,
        timestamp: datetime,
        pair: str,
        side: str,
        price: float,
        quantity: float,
        pnl: float,
        inventory_after: float,
        reason: str
    ) -> Optional[str]:
        """Create a backtest trade record"""
        try:
            data = {
                "run_id": run_id,
                "timestamp": self._datetime_to_str(timestamp),
                "pair": pair,
                "side": side,
                "price": price,
                "quantity": quantity,
                "pnl": pnl,
                "inventory_after": inventory_after,
                "reason": reason
            }

            response = requests.post(
                f"{self.url}/api/collections/backtest_trades/records",
                json=data,
                headers=self._get_headers(),
                timeout=10
            )
            response.raise_for_status()
            return response.json().get('id')
        except requests.exceptions.RequestException as e:
            print(f"Failed to create backtest trade: {e}")
            return None

    def health_check(self) -> bool:
        """
        Check if PocketBase server is reachable.

        Returns:
            True if server is healthy
        """
        try:
            response = requests.get(f"{self.url}/api/health", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
