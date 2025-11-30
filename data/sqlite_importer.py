"""
SQLite Importer for RTK Market Making System

Imports trade data from external SQLite databases into PocketBase.
Handles schema transformation and batch imports with progress tracking.
"""

import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import sys

from data.pocketbase_client import PocketBaseClient, Trade


@dataclass
class ImportStats:
    """Statistics from import operation"""
    total_records: int
    imported: int
    skipped: int
    errors: int
    duration_seconds: float


class SQLiteImporter:
    """
    Import trades from external SQLite database to PocketBase.

    RTK Data Migration: Moving external data to our Base Station (PocketBase).
    """

    def __init__(self, pb_client: PocketBaseClient):
        """
        Initialize SQLite importer.

        Args:
            pb_client: PocketBase client instance
        """
        self.pb_client = pb_client

    def inspect_sqlite_schema(self, sqlite_path: str) -> Dict[str, Any]:
        """
        Inspect SQLite database schema.

        Args:
            sqlite_path: Path to SQLite database file

        Returns:
            Dictionary with schema information
        """
        try:
            conn = sqlite3.connect(sqlite_path)
            cursor = conn.cursor()

            # Get list of tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row[0] for row in cursor.fetchall()]

            schema_info = {}
            for table in tables:
                # Get column info for each table
                cursor.execute(f"PRAGMA table_info({table});")
                columns = cursor.fetchall()

                # Get row count
                cursor.execute(f"SELECT COUNT(*) FROM {table};")
                row_count = cursor.fetchone()[0]

                schema_info[table] = {
                    "columns": [
                        {"name": col[1], "type": col[2], "notnull": col[3], "pk": col[5]}
                        for col in columns
                    ],
                    "row_count": row_count
                }

            conn.close()

            return {
                "tables": tables,
                "schema": schema_info
            }
        except sqlite3.Error as e:
            print(f"Error inspecting SQLite database: {e}")
            return {}

    def _parse_timestamp(self, value: Any) -> datetime:
        """
        Parse timestamp from various formats.

        Args:
            value: Timestamp value (string, int, or datetime)

        Returns:
            Parsed datetime object
        """
        if isinstance(value, datetime):
            return value

        if isinstance(value, (int, float)):
            # Unix timestamp
            return datetime.fromtimestamp(value)

        if isinstance(value, str):
            # Try common datetime formats
            formats = [
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%S.%f",
                "%Y-%m-%dT%H:%M:%S.%fZ",
                "%Y-%m-%d",
            ]

            for fmt in formats:
                try:
                    return datetime.strptime(value, fmt)
                except ValueError:
                    continue

            # Try ISO format
            try:
                return datetime.fromisoformat(value.replace('Z', '+00:00'))
            except:
                pass

        raise ValueError(f"Unable to parse timestamp: {value}")

    def _map_sqlite_row_to_trade(
        self,
        row: Dict[str, Any],
        column_mapping: Optional[Dict[str, str]] = None
    ) -> Trade:
        """
        Map SQLite row to Trade dataclass.

        Args:
            row: Dictionary of column values from SQLite
            column_mapping: Optional mapping of SQLite columns to Trade fields
                           e.g., {"time": "timestamp", "hash": "tx_hash"}

        Returns:
            Trade instance
        """
        if column_mapping is None:
            column_mapping = {}

        # Helper to get value with mapping
        def get_value(target_field: str, default: Any = None) -> Any:
            # Check if there's a custom mapping for this field
            sqlite_field = column_mapping.get(target_field, target_field)
            return row.get(sqlite_field, default)

        # Parse timestamp
        timestamp_value = get_value("timestamp") or get_value("time") or get_value("created_at")
        timestamp = self._parse_timestamp(timestamp_value)

        # Get block number
        block_number = int(get_value("block_number") or get_value("block") or 0)

        # Get pair
        pair = get_value("pair") or get_value("market") or get_value("symbol") or "UNKNOWN"

        # Get price
        price = float(get_value("price"))

        # Get amounts
        amount_base = float(get_value("amount_base") or get_value("amount") or get_value("quantity") or 0)
        amount_quote = float(get_value("amount_quote") or get_value("quote_amount") or 0)

        # Get side (buy/sell)
        side_value = get_value("side") or get_value("type") or "buy"
        side = side_value.lower() if isinstance(side_value, str) else "buy"

        # Normalize side to "buy" or "sell"
        if side in ["bid", "long", "0"]:
            side = "buy"
        elif side in ["ask", "short", "1"]:
            side = "sell"

        # Get transaction hash
        tx_hash = get_value("tx_hash") or get_value("hash") or get_value("transaction_hash") or f"unknown_{timestamp.timestamp()}"

        # Get source
        source = get_value("source") or "sqlite_import"

        return Trade(
            timestamp=timestamp,
            block_number=block_number,
            pair=pair,
            price=price,
            amount_base=amount_base,
            amount_quote=amount_quote,
            side=side,
            tx_hash=tx_hash,
            source=source
        )

    def import_trades(
        self,
        sqlite_path: str,
        table_name: str = "trades",
        column_mapping: Optional[Dict[str, str]] = None,
        batch_size: int = 100,
        limit: Optional[int] = None,
        skip_duplicates: bool = True
    ) -> ImportStats:
        """
        Import trades from SQLite database to PocketBase.

        Args:
            sqlite_path: Path to SQLite database file
            table_name: Name of the table containing trades
            column_mapping: Optional mapping of SQLite columns to Trade fields
            batch_size: Number of records to import per batch
            limit: Maximum number of records to import (None for all)
            skip_duplicates: Skip records with duplicate tx_hash

        Returns:
            ImportStats with import results
        """
        start_time = datetime.now()

        try:
            # Connect to SQLite database
            conn = sqlite3.connect(sqlite_path)
            conn.row_factory = sqlite3.Row  # Enable column access by name
            cursor = conn.cursor()

            # Get total count
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            total_records = cursor.fetchone()[0]

            if limit:
                total_records = min(total_records, limit)

            print(f"Importing {total_records} trades from {sqlite_path}...")

            # Query trades
            query = f"SELECT * FROM {table_name}"
            if limit:
                query += f" LIMIT {limit}"

            cursor.execute(query)

            imported = 0
            skipped = 0
            errors = 0

            trades_batch = []

            for row in cursor:
                try:
                    # Convert row to dict
                    row_dict = dict(row)

                    # Map to Trade dataclass
                    trade = self._map_sqlite_row_to_trade(row_dict, column_mapping)

                    trades_batch.append(trade)

                    # Import batch when full
                    if len(trades_batch) >= batch_size:
                        batch_imported = self._import_batch(trades_batch, skip_duplicates)
                        imported += batch_imported
                        skipped += (len(trades_batch) - batch_imported)

                        print(f"Progress: {imported + skipped}/{total_records} " f"({imported} imported, {skipped} skipped, {errors} errors)")

                        trades_batch = []

                except Exception as e:
                    print(f"Error processing row: {e}")
                    errors += 1

            # Import remaining trades
            if trades_batch:
                batch_imported = self._import_batch(trades_batch, skip_duplicates)
                imported += batch_imported
                skipped += (len(trades_batch) - batch_imported)

            conn.close()

            duration = (datetime.now() - start_time).total_seconds()

            print(f"\nImport complete!")
            print(f"Total: {total_records}, Imported: {imported}, " f"Skipped: {skipped}, Errors: {errors}")
            print(f"Duration: {duration:.2f} seconds")

            return ImportStats(
                total_records=total_records,
                imported=imported,
                skipped=skipped,
                errors=errors,
                duration_seconds=duration
            )

        except sqlite3.Error as e:
            print(f"SQLite error: {e}")
            duration = (datetime.now() - start_time).total_seconds()
            return ImportStats(
                total_records=0,
                imported=0,
                skipped=0,
                errors=1,
                duration_seconds=duration
            )

    def _import_batch(self, trades: List[Trade], skip_duplicates: bool) -> int:
        """
        Import a batch of trades.

        Args:
            trades: List of Trade instances
            skip_duplicates: Skip records with duplicate tx_hash

        Returns:
            Number of successfully imported trades
        """
        imported = 0
        for trade in trades:
            try:
                result = self.pb_client.create_trade(trade)
                if result:
                    imported += 1
            except Exception as e:
                if skip_duplicates and "duplicate" in str(e).lower():
                    # Skip duplicate
                    pass
                else:
                    print(f"Error importing trade: {e}")

        return imported

    def preview_import(
        self,
        sqlite_path: str,
        table_name: str = "trades",
        column_mapping: Optional[Dict[str, str]] = None,
        num_rows: int = 5
    ) -> List[Trade]:
        """
        Preview import by converting a few rows without importing.

        Args:
            sqlite_path: Path to SQLite database file
            table_name: Name of the table containing trades
            column_mapping: Optional mapping of SQLite columns to Trade fields
            num_rows: Number of rows to preview

        Returns:
            List of Trade instances
        """
        try:
            conn = sqlite3.connect(sqlite_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute(f"SELECT * FROM {table_name} LIMIT {num_rows}")

            trades = []
            for row in cursor:
                row_dict = dict(row)
                trade = self._map_sqlite_row_to_trade(row_dict, column_mapping)
                trades.append(trade)

            conn.close()

            return trades

        except Exception as e:
            print(f"Error previewing import: {e}")
            return []


def main():
    """CLI for SQLite import"""
    if len(sys.argv) < 2:
        print("Usage: python sqlite_importer.py <sqlite_path> [--table TABLE] [--inspect]")
        sys.exit(1)

    sqlite_path = sys.argv[1]

    # Check for --inspect flag
    if "--inspect" in sys.argv:
        from config.settings import settings
        pb_client = PocketBaseClient(
            settings.pocketbase.url,
            settings.pocketbase.admin_email,
            settings.pocketbase.admin_password
        )
        importer = SQLiteImporter(pb_client)
        schema = importer.inspect_sqlite_schema(sqlite_path)

        print("\n=== SQLite Schema ===")
        print(f"Tables: {schema.get('tables', [])}")
        print("\nSchema Details:")
        for table, info in schema.get('schema', {}).items():
            print(f"\nTable: {table}")
            print(f"  Row Count: {info['row_count']}")
            print(f"  Columns:")
            for col in info['columns']:
                print(f"    - {col['name']} ({col['type']})")

        sys.exit(0)

    # Get table name
    table_name = "trades"
    if "--table" in sys.argv:
        table_idx = sys.argv.index("--table")
        if table_idx + 1 < len(sys.argv):
            table_name = sys.argv[table_idx + 1]

    # Initialize importer
    from config.settings import settings
    pb_client = PocketBaseClient(
        settings.pocketbase.url,
        settings.pocketbase.admin_email,
        settings.pocketbase.admin_password
    )
    importer = SQLiteImporter(pb_client)

    # Preview import
    print("\n=== Preview Import ===")
    preview = importer.preview_import(sqlite_path, table_name, num_rows=3)
    for i, trade in enumerate(preview, 1):
        print(f"\nRow {i}:")
        print(f"  Timestamp: {trade.timestamp}")
        print(f"  Pair: {trade.pair}")
        print(f"  Price: {trade.price}")
        print(f"  Amount Base: {trade.amount_base}")
        print(f"  Side: {trade.side}")
        print(f"  TX Hash: {trade.tx_hash}")

    # Confirm import
    response = input("\nProceed with full import? (yes/no): ")
    if response.lower() == "yes":
        print("\nStarting import...")
        stats = importer.import_trades(sqlite_path, table_name)
        print(f"\nImport completed: {stats}")
    else:
        print("Import cancelled.")


if __name__ == "__main__":
    main()
