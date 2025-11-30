"""
Unit tests for PocketBase Client

Tests CRUD operations and data transformations.
"""

import pytest
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock
import requests

from data.pocketbase_client import (
    PocketBaseClient,
    Trade,
    OrderbookSnapshot,
    VPINReading,
    MomentumSignal,
    RTKSignal,
    StrategyQuote
)


class TestPocketBaseClient:
    """Test suite for PocketBaseClient"""

    def setup_method(self):
        """Setup test fixtures"""
        self.client = PocketBaseClient(
            url="http://localhost:8090",
            email="test@example.com",
            password="test_password"
        )

    @patch('requests.post')
    def test_authenticate_success(self, mock_post):
        """Test successful authentication"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"token": "test_token"}
        mock_post.return_value = mock_response

        client = PocketBaseClient(
            url="http://localhost:8090",
            email="admin@test.com",
            password="password"
        )

        assert client.token == "test_token"
        assert client.token_expires > 0

    @patch('requests.post')
    def test_authenticate_failure(self, mock_post):
        """Test authentication failure"""
        mock_post.side_effect = requests.exceptions.RequestException("Auth failed")

        client = PocketBaseClient(
            url="http://localhost:8090",
            email="admin@test.com",
            password="wrong_password"
        )

        assert client.token is None

    def test_datetime_to_str(self):
        """Test datetime to string conversion"""
        dt = datetime(2025, 11, 30, 12, 30, 45, 123000)
        result = self.client._datetime_to_str(dt)
        assert result == "2025-11-30 12:30:45.123Z"

    @patch('requests.post')
    def test_create_trade_success(self, mock_post):
        """Test successful trade creation"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": "test_id_123"}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        trade = Trade(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            block_number=1000,
            pair="LINEA/WETH",
            price=1800.50,
            amount_base=10.5,
            amount_quote=18905.25,
            side="buy",
            tx_hash="0xabc123",
            source="test"
        )

        result = self.client.create_trade(trade)
        assert result == "test_id_123"
        assert mock_post.called

    @patch('requests.post')
    def test_create_trade_failure(self, mock_post):
        """Test trade creation failure"""
        mock_post.side_effect = requests.exceptions.RequestException("Network error")

        trade = Trade(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            block_number=1000,
            pair="LINEA/WETH",
            price=1800.50,
            amount_base=10.5,
            amount_quote=18905.25,
            side="buy",
            tx_hash="0xabc123",
            source="test"
        )

        result = self.client.create_trade(trade)
        assert result is None

    @patch('requests.get')
    def test_query_trades(self, mock_get):
        """Test querying trades"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "items": [
                {
                    "id": "1",
                    "pair": "LINEA/WETH",
                    "price": 1800.0,
                    "side": "buy"
                },
                {
                    "id": "2",
                    "pair": "LINEA/WETH",
                    "price": 1805.0,
                    "side": "sell"
                }
            ]
        }
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        results = self.client.query_trades(pair="LINEA/WETH", limit=2)
        assert len(results) == 2
        assert results[0]["price"] == 1800.0
        assert results[1]["side"] == "sell"

    @patch('requests.post')
    def test_create_vpin_reading(self, mock_post):
        """Test creating VPIN reading"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": "vpin_123"}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        vpin = VPINReading(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            pair="LINEA/WETH",
            bucket_number=10,
            bucket_volume=10000.0,
            buy_volume=6000.0,
            sell_volume=4000.0,
            vpin=0.2,
            toxicity_score=0.15,
            is_toxic=False,
            window_size=50
        )

        result = self.client.create_vpin_reading(vpin)
        assert result == "vpin_123"

    @patch('requests.post')
    def test_create_rtk_signal(self, mock_post):
        """Test creating RTK signal"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": "rtk_123"}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        rtk_signal = RTKSignal(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            pair="LINEA/WETH",
            ref_price_dex=1800.0,
            ref_price_cex=1801.0,
            ref_price_oracle=1800.5,
            ref_price_weighted=1800.5,
            constellation_count=3,
            constellation_quality=0.95,
            spoofing_detected=False,
            spoofing_confidence=0.0,
            spoofing_reason="",
            as_reservation_price=1800.0,
            vpin_adjustment=0.0,
            momentum_bias=0.5,
            final_mid=1800.5
        )

        result = self.client.create_rtk_signal(rtk_signal)
        assert result == "rtk_123"

    @patch('requests.post')
    def test_create_strategy_quote(self, mock_post):
        """Test creating strategy quote"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": "quote_123"}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        quote = StrategyQuote(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            pair="LINEA/WETH",
            inventory=50.0,
            gamma=0.1,
            sigma=0.02,
            T_minus_t=300.0,
            reservation_price=1800.0,
            optimal_spread=2.0,
            bid_price=1799.0,
            ask_price=1801.0,
            vpin_spread_multiplier=1.0,
            momentum_skew=0.0,
            should_quote=True
        )

        result = self.client.create_strategy_quote(quote)
        assert result == "quote_123"

    @patch('requests.get')
    def test_health_check_success(self, mock_get):
        """Test health check success"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        assert self.client.health_check() is True

    @patch('requests.get')
    def test_health_check_failure(self, mock_get):
        """Test health check failure"""
        mock_get.side_effect = requests.exceptions.RequestException("Connection failed")

        assert self.client.health_check() is False

    def test_batch_create_trades(self):
        """Test batch trade creation"""
        trades = [
            Trade(
                timestamp=datetime(2025, 11, 30, 12, i, 0),
                block_number=1000 + i,
                pair="LINEA/WETH",
                price=1800.0 + i,
                amount_base=10.0,
                amount_quote=18000.0,
                side="buy" if i % 2 == 0 else "sell",
                tx_hash=f"0xhash{i}",
                source="test"
            )
            for i in range(10)
        ]

        with patch.object(self.client, 'create_trade', return_value="test_id"):
            created = self.client.batch_create_trades(trades, batch_size=5)
            assert created == 10


class TestDataClasses:
    """Test dataclass functionality"""

    def test_trade_creation(self):
        """Test Trade dataclass creation"""
        trade = Trade(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            block_number=1000,
            pair="LINEA/WETH",
            price=1800.50,
            amount_base=10.5,
            amount_quote=18905.25,
            side="buy",
            tx_hash="0xabc123",
            source="test"
        )

        assert trade.pair == "LINEA/WETH"
        assert trade.price == 1800.50
        assert trade.side == "buy"

    def test_orderbook_snapshot_creation(self):
        """Test OrderbookSnapshot dataclass creation"""
        snapshot = OrderbookSnapshot(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            block_number=1000,
            pair="LINEA/WETH",
            current_price=1800.0,
            current_tick=100,
            bids=[{"price": 1799.0, "liquidity": 1000.0, "depth": 1}],
            asks=[{"price": 1801.0, "liquidity": 1000.0, "depth": 1}],
            total_bid_liquidity=1000.0,
            total_ask_liquidity=1000.0,
            bid_ask_imbalance=0.0,
            spread_bps=11.1
        )

        assert snapshot.current_price == 1800.0
        assert len(snapshot.bids) == 1
        assert len(snapshot.asks) == 1

    def test_vpin_reading_creation(self):
        """Test VPINReading dataclass creation"""
        vpin = VPINReading(
            timestamp=datetime(2025, 11, 30, 12, 0, 0),
            pair="LINEA/WETH",
            bucket_number=10,
            bucket_volume=10000.0,
            buy_volume=6000.0,
            sell_volume=4000.0,
            vpin=0.2,
            toxicity_score=0.15,
            is_toxic=False,
            window_size=50
        )

        assert vpin.vpin == 0.2
        assert vpin.is_toxic is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
