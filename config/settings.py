"""
Settings and Configuration Management

Loads environment variables and provides validated configuration
for the RTK Market Making System.
"""

import os
from typing import Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class PocketBaseConfig:
    """PocketBase connection configuration"""
    url: str
    admin_email: Optional[str]
    admin_password: Optional[str]

    def __post_init__(self):
        if not self.url:
            raise ValueError("POCKETBASE_URL is required")


@dataclass
class LineaRPCConfig:
    """Linea RPC endpoints configuration"""
    wss: str
    http: str

    def __post_init__(self):
        if not self.wss and not self.http:
            raise ValueError("At least one Linea RPC endpoint is required")


@dataclass
class DEXConfig:
    """DEX router addresses configuration"""
    lynex_router: Optional[str]
    syncswap_router: Optional[str]
    pancakeswap_router: Optional[str]


@dataclass
class PrivateKeyConfig:
    """Private key configuration for transaction signing"""
    testnet: Optional[str]
    mainnet: Optional[str]

    def get_key(self, network: str = "testnet") -> Optional[str]:
        """Get private key for specified network"""
        if network == "mainnet":
            return self.mainnet
        return self.testnet


@dataclass
class ExternalDataConfig:
    """External data source configuration"""
    nansen_api_key: Optional[str]
    quicknode_wss: Optional[str]


class Settings:
    """
    Global settings manager for RTK Market Making System.

    RTK Base Station Configuration: Centralized settings for all system components.
    """

    def __init__(self):
        """Initialize settings from environment variables"""
        self.pocketbase = PocketBaseConfig(
            url=os.getenv("POCKETBASE_URL", "http://localhost:8090"),
            admin_email=os.getenv("POCKETBASE_ADMIN_EMAIL"),
            admin_password=os.getenv("POCKETBASE_ADMIN_PASSWORD")
        )

        self.linea_rpc = LineaRPCConfig(
            wss=os.getenv("LINEA_RPC_WSS", "wss://rpc.linea.build"),
            http=os.getenv("LINEA_RPC_HTTP", "https://rpc.linea.build")
        )

        self.dex = DEXConfig(
            lynex_router=os.getenv("LYNEX_ROUTER"),
            syncswap_router=os.getenv("SYNCSWAP_ROUTER"),
            pancakeswap_router=os.getenv("PANCAKESWAP_ROUTER")
        )

        self.private_keys = PrivateKeyConfig(
            testnet=os.getenv("PRIVATE_KEY_TESTNET"),
            mainnet=os.getenv("PRIVATE_KEY_MAINNET")
        )

        self.external_data = ExternalDataConfig(
            nansen_api_key=os.getenv("NANSEN_API_KEY"),
            quicknode_wss=os.getenv("QUICKNODE_WSS")
        )

        # Strategy parameters (can be overridden)
        self.gamma = float(os.getenv("GAMMA", "0.1"))
        self.k = float(os.getenv("K", "1.5"))
        self.T = float(os.getenv("T", "300.0"))
        self.max_inventory = float(os.getenv("MAX_INVENTORY", "1000.0"))
        self.vpin_threshold = float(os.getenv("VPIN_THRESHOLD", "0.4"))
        self.bucket_volume = float(os.getenv("BUCKET_VOLUME", "10000.0"))

    def validate(self) -> bool:
        """
        Validate critical configuration settings.

        Returns:
            True if all critical settings are valid
        """
        try:
            # Check PocketBase configuration
            if not self.pocketbase.url:
                print("ERROR: POCKETBASE_URL is not set")
                return False

            # Check Linea RPC configuration
            if not self.linea_rpc.wss and not self.linea_rpc.http:
                print("ERROR: At least one Linea RPC endpoint is required")
                return False

            # Validate strategy parameters
            if self.gamma <= 0:
                print("ERROR: GAMMA must be positive")
                return False

            if self.k <= 0:
                print("ERROR: K must be positive")
                return False

            if self.T <= 0:
                print("ERROR: T must be positive")
                return False

            if self.max_inventory <= 0:
                print("ERROR: MAX_INVENTORY must be positive")
                return False

            if not (0 < self.vpin_threshold < 1):
                print("ERROR: VPIN_THRESHOLD must be between 0 and 1")
                return False

            if self.bucket_volume <= 0:
                print("ERROR: BUCKET_VOLUME must be positive")
                return False

            return True
        except Exception as e:
            print(f"ERROR: Configuration validation failed: {e}")
            return False

    def __repr__(self) -> str:
        """String representation (hiding sensitive data)"""
        return f"""Settings(
    PocketBase: {self.pocketbase.url}
    Linea RPC HTTP: {self.linea_rpc.http}
    Linea RPC WSS: {self.linea_rpc.wss[:30]}...
    Lynex Router: {self.dex.lynex_router[:10] if self.dex.lynex_router else 'Not set'}...
    SyncSwap Router: {self.dex.syncswap_router[:10] if self.dex.syncswap_router else 'Not set'}...
    PancakeSwap Router: {self.dex.pancakeswap_router[:10] if self.dex.pancakeswap_router else 'Not set'}...
    Private Key (testnet): {'Set' if self.private_keys.testnet else 'Not set'}
    Private Key (mainnet): {'Set' if self.private_keys.mainnet else 'Not set'}
    Nansen API: {'Set' if self.external_data.nansen_api_key else 'Not set'}
    Strategy Params:
        gamma: {self.gamma}
        k: {self.k}
        T: {self.T}
        max_inventory: {self.max_inventory}
        vpin_threshold: {self.vpin_threshold}
        bucket_volume: {self.bucket_volume}
)"""


# Global settings instance
settings = Settings()


# Convenience function to get settings
def get_settings() -> Settings:
    """Get the global settings instance"""
    return settings
