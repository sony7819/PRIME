"""
Data Collector - Binance Futures OHLCV + BTC Dominance
=======================================================
Fetches OHLCV data for all USDT perpetual contracts and BTC dominance.
Supports incremental fetching, local caching, and proper rate limiting.

Binance Futures API limits:
  - 2400 request weight per minute per IP
  - futures_klines: weight 5 per call (with limit<=1500)
  - Safe budget: ~400 calls/min -> ~6.5 calls/sec -> 1 call per 0.15s
  - We use conservative 1 call per 0.2s with burst protection
"""

import time
import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional
from collections import deque

import pandas as pd
import numpy as np

try:
    from binance.client import Client
    from binance.exceptions import BinanceAPIException
    HAS_BINANCE = True
except ImportError:
    HAS_BINANCE = False

from data.cache import DataCache
import config

logger = logging.getLogger(__name__)


# =================================================================
# Rate Limiter
# =================================================================
class RateLimiter:
    """
    Sliding-window rate limiter.
    Tracks request timestamps and blocks when approaching the limit.
    """

    def __init__(self, max_requests: int = 2000, window_sec: int = 60):
        """
        Parameters
        ----------
        max_requests : max requests allowed in the window (use <2400 for safety)
        window_sec : window duration in seconds
        """
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._timestamps: deque = deque()
        self._lock = threading.Lock()

    def acquire(self):
        """Wait if necessary, then record a request."""
        with self._lock:
            now = time.monotonic()
            # Purge old timestamps outside the window
            cutoff = now - self.window_sec
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()

            # If at capacity, wait until the oldest request falls out
            if len(self._timestamps) >= self.max_requests:
                wait_until = self._timestamps[0] + self.window_sec
                sleep_time = wait_until - now + 0.1  # +0.1s buffer
                if sleep_time > 0:
                    logger.info(
                        f"Rate limit: {len(self._timestamps)}/{self.max_requests} "
                        f"requests in window. Waiting {sleep_time:.1f}s..."
                    )
                    self._lock.release()
                    time.sleep(sleep_time)
                    self._lock.acquire()
                    # Re-purge after sleep
                    now = time.monotonic()
                    cutoff = now - self.window_sec
                    while self._timestamps and self._timestamps[0] < cutoff:
                        self._timestamps.popleft()

            self._timestamps.append(time.monotonic())

    @property
    def current_usage(self) -> int:
        now = time.monotonic()
        cutoff = now - self.window_sec
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
        return len(self._timestamps)


# =================================================================
# Data Collector
# =================================================================
class BinanceDataCollector:
    """Collects OHLCV data from Binance Futures API with caching and rate limiting."""

    KLINE_LIMIT = 1500  # Binance max per request

    TIMEFRAME_MS = {
        "1m":  60_000,
        "5m":  300_000,
        "30m": 1_800_000,
        "1h":  3_600_000,
        "1d":  86_400_000,
    }

    def _estimate_pages(self, timeframe: str) -> int:
        """Estimate paginated requests needed per symbol for current BACKTEST_DAYS."""
        candles_per_day = {
            "1m": 1440, "5m": 288, "30m": 48, "1h": 24, "1d": 1,
        }
        cpd = candles_per_day.get(timeframe, 24)
        total_candles = cpd * config.BACKTEST_DAYS
        return max(1, -(-total_candles // self.KLINE_LIMIT))  # ceil division

    def __init__(self, api_key: str = "", api_secret: str = ""):
        if not HAS_BINANCE:
            raise ImportError(
                "python-binance is required. Install: pip install python-binance"
            )
        self.client = Client(api_key or config.BINANCE_API_KEY,
                             api_secret or config.BINANCE_API_SECRET)
        self.cache = DataCache()
        # Conservative: 2000 of 2400 budget, leaves headroom for other calls
        self.rate_limiter = RateLimiter(max_requests=2000, window_sec=60)

    # ----------------------------------------------------------
    # Universe
    # ----------------------------------------------------------
    def get_futures_universe(self) -> List[str]:
        """Get all USDT perpetual symbols meeting volume filter."""
        cached = self.cache.load_universe()
        if cached is not None:
            logger.info(f"Loaded universe from cache: {len(cached)} symbols")
            return cached

        self.rate_limiter.acquire()
        info = self.client.futures_exchange_info()
        symbols = []
        for s in info["symbols"]:
            sym = s["symbol"]
            # Skip non-ASCII symbols (e.g. Chinese character coins)
            if not sym.isascii():
                continue
            if (s["quoteAsset"] == config.QUOTE_ASSET
                    and s["contractType"] == "PERPETUAL"
                    and s["status"] == "TRADING"
                    and sym not in config.EXCLUDED_SYMBOLS):
                symbols.append(sym)

        self.rate_limiter.acquire()
        tickers = self.client.futures_ticker()
        vol_map = {t["symbol"]: float(t["quoteVolume"]) for t in tickers}
        symbols = [
            s for s in symbols
            if vol_map.get(s, 0) >= config.MIN_24H_VOLUME_USDT
        ]
        symbols.sort()

        self.cache.save_universe(symbols)
        logger.info(f"Fetched universe: {len(symbols)} symbols")
        return symbols

    # ----------------------------------------------------------
    # OHLCV - Single Symbol/Timeframe
    # ----------------------------------------------------------
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_days_ago: int = config.BACKTEST_DAYS,
        end_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV for a symbol/timeframe with caching and rate limiting.
        Only fetches what's missing (incremental).
        """
        if end_dt is None:
            end_dt = datetime.now(timezone.utc)

        start_dt = end_dt - timedelta(days=start_days_ago + 2)  # buffer

        # Check cache
        cached_df = self.cache.load_ohlcv(symbol, timeframe)
        if cached_df is not None and len(cached_df) > 0:
            last_ts = cached_df.index.max()
            if last_ts >= end_dt - timedelta(hours=2):
                logger.debug(f"Cache hit: {symbol} {timeframe}")
                mask = (cached_df.index >= start_dt) & (cached_df.index <= end_dt)
                return cached_df.loc[mask]
            # Incremental: fetch only from last cached point
            start_dt = last_ts
        else:
            cached_df = pd.DataFrame()

        # Fetch from Binance with rate limiting and backoff
        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)

        all_klines = []
        current_start = start_ms
        max_retries = 5

        while current_start < end_ms:
            retries = 0
            klines = None

            while retries < max_retries:
                try:
                    self.rate_limiter.acquire()
                    klines = self.client.futures_klines(
                        symbol=symbol,
                        interval=timeframe,
                        startTime=current_start,
                        endTime=end_ms,
                        limit=self.KLINE_LIMIT,
                    )
                    break  # success

                except BinanceAPIException as e:
                    if e.code == -1003:  # Rate limit
                        retries += 1
                        wait = min(2 ** retries * 5, 60)  # 10s, 20s, 40s, 60s, 60s
                        logger.warning(
                            f"Rate limited on {symbol} {timeframe}. "
                            f"Retry {retries}/{max_retries}, waiting {wait}s..."
                        )
                        time.sleep(wait)
                    else:
                        logger.warning(f"API error {symbol} {timeframe}: {e}")
                        break  # Non-rate-limit error, skip

            if klines is None or len(klines) == 0:
                break

            all_klines.extend(klines)
            current_start = klines[-1][0] + self.TIMEFRAME_MS.get(timeframe, 60_000)

        if not all_klines:
            return cached_df

        new_df = self._parse_klines(all_klines)

        # Merge with cache
        if len(cached_df) > 0:
            combined = pd.concat([cached_df, new_df])
            combined = combined[~combined.index.duplicated(keep="last")]
            combined.sort_index(inplace=True)
        else:
            combined = new_df

        self.cache.save_ohlcv(symbol, timeframe, combined)

        mask = (combined.index >= (end_dt - timedelta(days=start_days_ago + 2))) & \
               (combined.index <= end_dt)
        return combined.loc[mask]

    # ----------------------------------------------------------
    # OHLCV - All Symbols x Timeframes (with smart ordering)
    # ----------------------------------------------------------
    def fetch_all_ohlcv(
        self,
        symbols: List[str],
        timeframes: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Fetch OHLCV for all symbols x timeframes.
        Fetches lighter timeframes first (1d, 1h, 30m, 5m, 1m)
        to get usable data quickly.
        """
        if timeframes is None:
            timeframes = config.TIMEFRAMES

        # Sort timeframes: heaviest last (1m needs ~29 pages per symbol)
        tf_order = ["1d", "1h", "30m", "5m", "1m"]
        timeframes_sorted = [tf for tf in tf_order if tf in timeframes]

        # Estimate total API calls
        n_symbols = len(symbols)
        est_calls = sum(
            n_symbols * self._estimate_pages(tf)
            for tf in timeframes_sorted
        )
        est_minutes = est_calls / 2000 * 60  # at 2000 req/min
        logger.info(
            f"Data fetch plan: {n_symbols} symbols x {len(timeframes_sorted)} TFs "
            f"~{est_calls} API calls ~{est_minutes:.0f}s minimum"
        )

        data = {}
        total = n_symbols * len(timeframes_sorted)
        count = 0
        cache_hits = 0

        for tf in timeframes_sorted:
            pages_per = self._estimate_pages(tf)
            logger.info(
                f"--- Timeframe: {tf} ({pages_per} pages/symbol) ---"
            )

            for symbol in symbols:
                count += 1

                if symbol not in data:
                    data[symbol] = {}

                # Quick cache check before logging
                cached = self.cache.load_ohlcv(symbol, tf)
                if cached is not None and len(cached) > 0:
                    last_ts = cached.index.max()
                    if last_ts >= datetime.now(timezone.utc) - timedelta(hours=2):
                        # Apply date filter (same as fetch_ohlcv)
                        cutoff = datetime.now(timezone.utc) - timedelta(days=config.BACKTEST_DAYS + 2)
                        data[symbol][tf] = cached.loc[cached.index >= cutoff]
                        cache_hits += 1
                        continue  # Skip API call entirely

                if count % 10 == 0 or count == 1:
                    logger.info(
                        f"[{count}/{total}] {symbol} {tf} "
                        f"(rate: {self.rate_limiter.current_usage}/2000 rpm, "
                        f"cache hits: {cache_hits})"
                    )

                try:
                    df = self.fetch_ohlcv(symbol, tf)
                    if len(df) > 0:
                        data[symbol][tf] = df
                except Exception as e:
                    logger.error(f"Failed: {symbol} {tf}: {e}")
                    continue

        logger.info(
            f"Fetch complete: {count} tasks, {cache_hits} cache hits, "
            f"{count - cache_hits} API fetches"
        )
        return data

    # ----------------------------------------------------------
    # BTC Dominance
    # ----------------------------------------------------------
    def fetch_btc_dominance(
        self,
        start_days_ago: int = config.BACKTEST_DAYS,
    ) -> pd.DataFrame:
        """
        Approximate BTC Dominance using volume-based proxy.
        BTC.D ~ BTC_volume / (BTC_volume + top_alt_volumes)
        """
        cached = self.cache.load_btc_dominance()
        if cached is not None and len(cached) > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=2)
            if cached.index.max() >= cutoff:
                logger.info("BTC Dominance loaded from cache")
                trim_from = datetime.now(timezone.utc) - timedelta(days=start_days_ago + 2)
                return cached.loc[cached.index >= trim_from]

        # Fetch BTCUSDT 1h data
        btc_df = self.fetch_ohlcv("BTCUSDT", "1h", start_days_ago + 2)
        if len(btc_df) == 0:
            logger.error("Failed to fetch BTCUSDT for dominance")
            return pd.DataFrame()

        # Fetch top alt volumes (sample top 20)
        self.rate_limiter.acquire()
        tickers = self.client.futures_ticker()
        vol_sorted = sorted(tickers, key=lambda x: float(x["quoteVolume"]), reverse=True)
        top_alts = [
            t["symbol"] for t in vol_sorted[:30]
            if t["symbol"].endswith("USDT")
            and t["symbol"] != "BTCUSDT"
            and t["symbol"] not in config.EXCLUDED_SYMBOLS
        ][:20]

        alt_volumes = []
        for sym in top_alts:
            try:
                df = self.fetch_ohlcv(sym, "1h", start_days_ago + 2)
                if len(df) > 0:
                    alt_volumes.append(df["volume_quote"])
            except Exception:
                continue

        if not alt_volumes:
            logger.error("Failed to fetch alt volumes for dominance")
            return pd.DataFrame()

        total_alt_vol = pd.concat(alt_volumes, axis=1).sum(axis=1)
        btc_vol = btc_df["volume_quote"]

        common_idx = btc_vol.index.intersection(total_alt_vol.index)
        btc_vol = btc_vol.loc[common_idx]
        total_alt_vol = total_alt_vol.loc[common_idx]

        total_vol = btc_vol + total_alt_vol
        btc_dominance = btc_vol / total_vol.replace(0, np.nan)

        dom_df = pd.DataFrame({
            "btc_dominance": btc_dominance,
            "btc_vol": btc_vol,
            "total_vol": total_vol,
        })
        dom_df.dropna(inplace=True)

        self.cache.save_btc_dominance(dom_df)
        logger.info(f"BTC Dominance computed: {len(dom_df)} rows")
        return dom_df

    # ----------------------------------------------------------
    # Funding Rate
    # ----------------------------------------------------------
    def fetch_funding_rates(
        self,
        symbols: List[str],
        start_days_ago: int = config.BACKTEST_DAYS,
    ) -> Dict[str, pd.DataFrame]:
        """Fetch historical funding rates."""
        cached = self.cache.load_funding_rates()
        if cached is not None:
            # Trim to requested period
            trim_from = datetime.now(timezone.utc) - timedelta(days=start_days_ago + 1)
            trimmed = {}
            for sym, df in cached.items():
                trimmed[sym] = df.loc[df.index >= trim_from] if len(df) > 0 else df
            return trimmed

        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        start_ms = int(
            (datetime.now(timezone.utc) - timedelta(days=start_days_ago + 1)).timestamp() * 1000
        )

        result = {}
        for i, symbol in enumerate(symbols):
            if i % 20 == 0:
                logger.info(f"Funding rates: [{i}/{len(symbols)}]")
            try:
                self.rate_limiter.acquire()
                rates = self.client.futures_funding_rate(
                    symbol=symbol,
                    startTime=start_ms,
                    endTime=end_ms,
                    limit=1000,
                )
                if rates:
                    df = pd.DataFrame(rates)
                    df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
                    df["fundingRate"] = df["fundingRate"].astype(float)
                    df.set_index("fundingTime", inplace=True)
                    result[symbol] = df[["fundingRate"]]
            except Exception as e:
                logger.warning(f"Funding rate failed for {symbol}: {e}")

        self.cache.save_funding_rates(result)
        return result

    # ----------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------
    @staticmethod
    def _parse_klines(klines: list) -> pd.DataFrame:
        df = pd.DataFrame(klines, columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "volume_quote", "trades", "taker_buy_volume",
            "taker_buy_quote_volume", "ignore",
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)

        numeric_cols = ["open", "high", "low", "close", "volume",
                        "volume_quote", "trades", "taker_buy_volume",
                        "taker_buy_quote_volume"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df[numeric_cols]
