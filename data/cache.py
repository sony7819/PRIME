"""
Data Cache - Parquet-based local caching
=========================================
Caches OHLCV, BTC dominance, funding rates, and universe data
to avoid redundant API calls.
"""

import os
import json
import logging
from datetime import datetime, timezone
from typing import List, Dict, Optional

import pandas as pd

import config

logger = logging.getLogger(__name__)


class DataCache:
    """Parquet-based data cache for market data."""

    def __init__(self, cache_dir: str = config.CACHE_DIR):
        self.cache_dir = cache_dir
        self._ohlcv_dir = os.path.join(cache_dir, "ohlcv")
        self._meta_dir = os.path.join(cache_dir, "meta")
        os.makedirs(self._ohlcv_dir, exist_ok=True)
        os.makedirs(self._meta_dir, exist_ok=True)

    # ----------------------------------------------------------
    # OHLCV
    # ----------------------------------------------------------
    def _ohlcv_path(self, symbol: str, timeframe: str) -> str:
        return os.path.join(self._ohlcv_dir, f"{symbol}_{timeframe}.parquet")

    def load_ohlcv(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        path = self._ohlcv_path(symbol, timeframe)
        if not os.path.exists(path):
            return None
        try:
            df = pd.read_parquet(path)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
            return df
        except Exception as e:
            logger.warning(f"Cache read error {path}: {e}")
            return None

    def save_ohlcv(self, symbol: str, timeframe: str, df: pd.DataFrame):
        path = self._ohlcv_path(symbol, timeframe)
        try:
            df.to_parquet(path)
            logger.debug(f"Cached {symbol} {timeframe}: {len(df)} rows")
        except Exception as e:
            logger.warning(f"Cache write error {path}: {e}")

    # ----------------------------------------------------------
    # Universe
    # ----------------------------------------------------------
    def save_universe(self, symbols: List[str]):
        path = os.path.join(self._meta_dir, "universe.json")
        data = {
            "symbols": symbols,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def load_universe(self, max_age_hours: int = 24) -> Optional[List[str]]:
        path = os.path.join(self._meta_dir, "universe.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            updated = datetime.fromisoformat(data["updated_at"])
            if (datetime.now(timezone.utc) - updated).total_seconds() > max_age_hours * 3600:
                return None
            return data["symbols"]
        except Exception:
            return None

    # ----------------------------------------------------------
    # BTC Dominance
    # ----------------------------------------------------------
    def save_btc_dominance(self, df: pd.DataFrame):
        path = os.path.join(self._meta_dir, "btc_dominance.parquet")
        df.to_parquet(path)

    def load_btc_dominance(self) -> Optional[pd.DataFrame]:
        path = os.path.join(self._meta_dir, "btc_dominance.parquet")
        if not os.path.exists(path):
            return None
        try:
            df = pd.read_parquet(path)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
            return df
        except Exception:
            return None

    # ----------------------------------------------------------
    # Funding Rates
    # ----------------------------------------------------------
    def save_funding_rates(self, data: Dict[str, pd.DataFrame]):
        fdir = os.path.join(self._meta_dir, "funding")
        os.makedirs(fdir, exist_ok=True)
        for symbol, df in data.items():
            df.to_parquet(os.path.join(fdir, f"{symbol}.parquet"))

    def load_funding_rates(self, max_age_hours: int = 8) -> Optional[Dict[str, pd.DataFrame]]:
        fdir = os.path.join(self._meta_dir, "funding")
        if not os.path.exists(fdir):
            return None
        files = [f for f in os.listdir(fdir) if f.endswith(".parquet")]
        if not files:
            return None
        # Check freshness of first file
        first_path = os.path.join(fdir, files[0])
        mtime = datetime.fromtimestamp(os.path.getmtime(first_path), tz=timezone.utc)
        if (datetime.now(timezone.utc) - mtime).total_seconds() > max_age_hours * 3600:
            return None
        result = {}
        for f in files:
            symbol = f.replace(".parquet", "")
            try:
                df = pd.read_parquet(os.path.join(fdir, f))
                result[symbol] = df
            except Exception:
                continue
        return result if result else None

    # ----------------------------------------------------------
    # Clear
    # ----------------------------------------------------------
    def clear_all(self):
        """Remove all cached data."""
        import shutil
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir, exist_ok=True)
            os.makedirs(self._ohlcv_dir, exist_ok=True)
            os.makedirs(self._meta_dir, exist_ok=True)
        logger.info("Cache cleared")
