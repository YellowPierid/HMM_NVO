"""
Market data downloader with resilient retry logic and SQLite caching.
Implements exponential backoff for API failures and data validation.
"""

import sqlite3
import time
from datetime import datetime, timedelta
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

from config.settings import (
    CACHE_DB_PATH,
    CACHE_TTL_DAYS,
    MARKET_SYMBOLS,
    MAX_RETRIES,
    RETRY_BACKOFF_BASE,
    logger
)


class MarketDataDownloader:
    """
    Download market data with exponential backoff retry and SQLite caching.

    Features:
    - Automatic retry with exponential backoff (2^n seconds)
    - SQLite cache with TTL-based staleness checking
    - Data validation (gaps, anomalies, volume checks)
    - ASCII-safe logging (no emojis)
    """

    def __init__(
        self,
        cache_db: str = str(CACHE_DB_PATH),
        max_retries: int = MAX_RETRIES
    ):
        """
        Initialize downloader with cache database.

        Args:
            cache_db: Path to SQLite database for caching
            max_retries: Maximum number of download retry attempts
        """
        self.cache_db = cache_db
        self.max_retries = max_retries
        self._init_cache()

    def _init_cache(self):
        """Initialize SQLite cache database schema."""
        with sqlite3.connect(self.cache_db) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS market_data (
                    symbol TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    adj_close REAL,
                    volume INTEGER,
                    downloaded_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, date)
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_symbol_date
                ON market_data(symbol, date)
            """)
            conn.commit()
        logger.info(f"Initialized cache database at {self.cache_db}")

    def _get_from_cache(
        self,
        symbol: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        Retrieve data from cache if available and not stale.

        Args:
            symbol: Stock symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame if cached and fresh, None otherwise
        """
        with sqlite3.connect(self.cache_db) as conn:
            query = """
                SELECT date, open, high, low, close, adj_close, volume, downloaded_at
                FROM market_data
                WHERE symbol = ? AND date BETWEEN ? AND ?
                ORDER BY date
            """
            df = pd.read_sql_query(
                query,
                conn,
                params=(symbol, start_date, end_date)
            )
            
            # Manually convert datetime columns (parse_dates can cause issues in pandas 2.x)
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
                df['downloaded_at'] = pd.to_datetime(df['downloaded_at'])

            if df.empty:
                return None

            # Check staleness (all records must be fresh)
            cutoff = datetime.now() - timedelta(days=CACHE_TTL_DAYS)
            if (df['downloaded_at'] < cutoff).any():
                logger.info(f"Cache for {symbol} is stale, will re-download")
                return None

            # Set date as index and drop downloaded_at
            df = df.set_index('date').drop(columns=['downloaded_at'])
            df.index.name = 'Date'

            # Rename columns back to yfinance format (for compatibility with feature_builder.py)
            # Note: We store adj_close in DB, and return it as both 'Close' and 'Adj Close'
            # because older code expects 'Adj Close' but new yfinance only provides 'Close'
            df = df.rename(columns={
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'adj_close': 'Adj Close',  # For backward compatibility
                'volume': 'Volume'
            })

            logger.info(f"[SUCCESS] Loaded {symbol} from cache ({len(df)} rows)")
            return df

    def _is_stale(self, df: pd.DataFrame) -> bool:
        """
        Check if cached data is stale (not used in current flow but kept for API).

        Args:
            df: DataFrame with 'downloaded_at' column

        Returns:
            True if any row is stale
        """
        cutoff = datetime.now() - timedelta(days=CACHE_TTL_DAYS)
        return (df['downloaded_at'] < cutoff).any()

    def _save_to_cache(self, symbol: str, df: pd.DataFrame):
        """
        Save downloaded data to cache.

        Args:
            symbol: Stock symbol
            df: DataFrame with OHLCV data (index=Date)
        """
        with sqlite3.connect(self.cache_db) as conn:
            # Prepare data for insertion
            df_cache = df.reset_index()

            # Note: MultiIndex flattening now happens in download_symbol() before validation

            df_cache['symbol'] = symbol
            df_cache['downloaded_at'] = datetime.now().isoformat()

            # Handle yfinance API change: newer versions only return 'Close' (already adjusted)
            # Older versions return both 'Close' and 'Adj Close'
            if 'Adj Close' not in df_cache.columns and 'Close' in df_cache.columns:
                df_cache['Adj Close'] = df_cache['Close'].values  # Use .values to get ndarray, not Series

            # Rename columns to match schema
            df_cache = df_cache.rename(columns={
                'Date': 'date',
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Adj Close': 'adj_close',
                'Volume': 'volume'
            })

            # Convert date to string format for SQLite storage
            df_cache['date'] = df_cache['date'].astype(str)

            # Keep only required columns (drop extra ones like Dividends, Stock Splits)
            required_cols = ['symbol', 'date', 'open', 'high', 'low', 'close', 'adj_close', 'volume', 'downloaded_at']
            df_cache = df_cache[[col for col in required_cols if col in df_cache.columns]]

            # Delete existing records for this symbol/date range
            date_min = df_cache['date'].min()
            date_max = df_cache['date'].max()
            conn.execute("""
                DELETE FROM market_data
                WHERE symbol = ? AND date BETWEEN ? AND ?
            """, (symbol, date_min, date_max))

            # Insert new data - specify dtype to avoid pandas/SQL type conflicts
            try:
                df_cache.to_sql(
                    'market_data',
                    conn,
                    if_exists='append',
                    index=False,
                    dtype={
                        'symbol': 'TEXT',
                        'date': 'TEXT',
                        'open': 'REAL',
                        'high': 'REAL',
                        'low': 'REAL',
                        'close': 'REAL',
                        'adj_close': 'REAL',
                        'volume': 'INTEGER',
                        'downloaded_at': 'TEXT'
                    }
                )
                logger.info(f"Cached {len(df_cache)} rows for {symbol}")
            except Exception as e:
                logger.error(f"[ERROR] Failed to save to cache: {e}")
                logger.error(f"DataFrame columns: {df_cache.columns.tolist()}")
                logger.error(f"DataFrame dtypes:\n{df_cache.dtypes}")
                if len(df_cache) > 0:
                    logger.error(f"First row:\n{df_cache.iloc[0]}")
                raise

    def _validate_data(self, df: pd.DataFrame, symbol: str):
        """
        Validate downloaded data for anomalies.

        Checks:
        - No empty DataFrame
        - Volume > 0
        - Price jumps < 20% (daily)
        - No duplicate dates

        Args:
            df: Downloaded DataFrame
            symbol: Stock symbol (for logging)

        Raises:
            ValueError: If validation fails
        """
        if df.empty:
            raise ValueError(f"No data downloaded for {symbol}")

        # Check for duplicate dates
        if df.index.duplicated().any():
            raise ValueError(f"Duplicate dates found for {symbol}")

        # Check volume (skip for VIX which may have zero volume)
        if symbol not in ['^VIX', '^GSPC']:
            if 'Volume' in df.columns:
                if (df['Volume'] <= 0).any():
                    logger.warning(f"[WARN] {symbol} has zero volume days")

        # Check for extreme price jumps (>20% daily)
        # Use 'Adj Close' if available, otherwise use 'Close'
        price_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
        if price_col in df.columns:
            returns = df[price_col].pct_change()
            extreme_moves = returns.abs() > 0.20
            if extreme_moves.any():
                # Use boolean indexing to get dates where extreme moves occurred
                extreme_dates = df.index[extreme_moves].tolist()
                logger.warning(
                    f"[WARN] {symbol} has extreme moves (>20%) on: {extreme_dates}"
                )

        logger.info(f"[SUCCESS] Validation passed for {symbol}")

    def download_symbol(
        self,
        symbol: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        Download data for a symbol with retry logic and caching.

        Args:
            symbol: Stock symbol (e.g., 'NVO', '^VIX')
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            DataFrame with OHLCV data, indexed by Date

        Raises:
            Exception: If download fails after all retries
        """
        # Check cache first
        cached = self._get_from_cache(symbol, start_date, end_date)
        if cached is not None:
            return cached

        # Download with retry logic
        logger.info(f"Downloading {symbol} ({start_date} to {end_date})")

        for attempt in range(self.max_retries):
            try:
                # Download from yfinance
                data = yf.download(
                    symbol,
                    start=start_date,
                    end=end_date,
                    progress=False
                )

                if data.empty:
                    raise ValueError(f"No data returned for {symbol}")

                # Flatten MultiIndex columns if present (yfinance sometimes returns MultiIndex)
                # Do this BEFORE validation to ensure column access works correctly
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = [col[0] if isinstance(col, tuple) else col
                                   for col in data.columns]

                # Validate data
                self._validate_data(data, symbol)

                # Save to cache
                self._save_to_cache(symbol, data)

                logger.info(
                    f"[SUCCESS] Downloaded {symbol}: {len(data)} rows "
                    f"({attempt + 1}/{self.max_retries} attempts)"
                )
                return data

            except Exception as e:
                logger.error(f"[ERROR] Attempt {attempt + 1} failed for {symbol}: {e}")

                if attempt < self.max_retries - 1:
                    sleep_time = RETRY_BACKOFF_BASE ** attempt
                    logger.info(f"Retrying in {sleep_time} seconds...")
                    time.sleep(sleep_time)
                else:
                    logger.error(f"[ERROR] All retries exhausted for {symbol}")
                    raise

    def download_all(
        self,
        start_date: str,
        end_date: str,
        symbols: Optional[Dict[str, str]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Download all required market data.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            symbols: Optional dict of {symbol: description}, uses MARKET_SYMBOLS if None

        Returns:
            Dictionary mapping symbol to DataFrame
        """
        if symbols is None:
            symbols = MARKET_SYMBOLS

        data = {}
        for symbol, description in symbols.items():
            logger.info(f"Fetching {description} ({symbol})...")
            data[symbol] = self.download_symbol(symbol, start_date, end_date)

        logger.info(f"[SUCCESS] Downloaded {len(data)} symbols")
        return data


if __name__ == '__main__':
    # Test the downloader
    downloader = MarketDataDownloader()

    # Download recent data
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')

    data = downloader.download_all(start_date, end_date)

    print("\n" + "="*50)
    print("Download Summary:")
    print("="*50)
    for symbol, df in data.items():
        print(f"{symbol:>10}: {len(df):>5} rows from {df.index.min()} to {df.index.max()}")
