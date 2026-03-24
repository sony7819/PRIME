"""
volume_alt_long - Configuration
================================
All hyperparameters and settings for the trading bot.
"""

import os
from dataclasses import dataclass, field
from typing import List

# Auto-load .env file
from dotenv import load_dotenv
load_dotenv()  # Load .env file from project root

# ============================================================
# API Configuration
# ============================================================
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")

# ============================================================
# Universe Configuration
# ============================================================
QUOTE_ASSET = "USDT"
# Exclude stablecoins and wrapped tokens from alt universe
EXCLUDED_SYMBOLS = {
    "BTCUSDT", "USDCUSDT", "BUSDUSDT", "TUSDUSDT",
    "FDUSDUSDT", "EURUSDT", "DAIUSDT",
}

# Top 20 major coins - excluded from basket (small-cap basket only)
MAJOR_SYMBOLS = {
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT",
    "TRXUSDT", "SHIBUSDT", "TONUSDT", "MATICUSDT", "NEARUSDT",
    "UNIUSDT", "LTCUSDT", "BCHUSDT", "ICPUSDT", "FILUSDT",
}
BASKET_SIZE = 5  # number of non-major alts in basket

# ============================================================
# Portfolio Allocation
# ============================================================
PORTFOLIO_TOP_N = 5           # number of assets in portfolio
PORTFOLIO_WEIGHT = 0.19       # weight per asset (5 x 19% = 95%, 5% cash reserve)
PORTFOLIO_RESERVE = 0.05      # cash reserve
# Minimum 24h volume in USDT to be included in universe
MIN_24H_VOLUME_USDT = 50_000_000  # $50M minimum daily volume

# ============================================================
# Timeframe Configuration
# ============================================================
TIMEFRAMES = ["1m", "5m", "30m", "1h", "1d"]
# Lighter set: skip 1m to reduce API calls ~5x (1m = 29 pages/symbol vs 1 for others)
TIMEFRAMES_FAST = ["5m", "30m", "1h", "1d"]
# Primary timeframe for backtest rebalancing
PRIMARY_TIMEFRAME = "1h"
# Set to True to skip 1m data (much faster, ~5x fewer API calls)
USE_FAST_TIMEFRAMES = False

# ============================================================
# Backtest Configuration
# ============================================================
BACKTEST_DAYS = 30
# Assumed funding fee (annualized as 8h rate) if not available from API
DEFAULT_FUNDING_RATE_8H = 0.0001  # 0.01% per 8 hours (typical)

# ============================================================
# Strategy Generation Parameters
# ============================================================
# All strategies produce a SINGLE numeric score (x).
# Two thresholds (t_l > t_s) determine position:
#   x >= t_l -> LONG,  t_s <= x < t_l -> CASH,  x < t_s -> SHORT
#
# Speculative strategies only (range/arb removed):
#   Volume (V):     vol_ratio, vol_momentum
#   Price (C):      rsi, price_momentum
#   Mixed (V+C):    taker_buy_ratio, obv_ratio
#   External:       btc_dom_change
# ============================================================
@dataclass
class StrategyParams:
    """Lookback parameter grids for each strategy type."""

    # --- Volume-based ---
    vol_ratio_lookbacks: List[int] = field(
        default_factory=lambda: [12, 24, 48, 96]
    )
    vol_momentum_lookbacks: List[int] = field(
        default_factory=lambda: [6, 12, 24, 48]
    )
    # --- Price-based (OHLC) ---
    rsi_lookbacks: List[int] = field(
        default_factory=lambda: [6, 12, 24, 48]
    )
    price_momentum_lookbacks: List[int] = field(
        default_factory=lambda: [12, 24, 48, 96]
    )

    # --- Mixed (price + volume) ---
    taker_buy_lookbacks: List[int] = field(
        default_factory=lambda: [6, 12, 24, 48]
    )
    obv_fast_lookbacks: List[int] = field(
        default_factory=lambda: [6, 12]
    )
    obv_slow_lookbacks: List[int] = field(
        default_factory=lambda: [24, 48, 96]
    )

    # --- External ---
    btc_dom_lookbacks: List[int] = field(
        default_factory=lambda: [6, 12, 24, 48, 96]
    )

STRATEGY_PARAMS = StrategyParams()

# ============================================================
# Strategy Selection
# ============================================================
TOP_PERCENTILE = 0.10       # Top 10% by SR
TOP_K = 5                   # Number of strategies for voting
VOTING_METHOD = "sr_weighted"  # "majority" or "sr_weighted"

# ============================================================
# Execution Configuration
# ============================================================
# Execution Configuration
# ============================================================
REBALANCE_INTERVAL_HOURS = 1       # 1, 4, 8, or 24
REBALANCE_VALID_INTERVALS = [1, 4, 8, 24]
REBALANCE_RANDOM_OFFSET_MAX_SEC = 180  # 0~3 minutes random offset

INITIAL_CAPITAL_USD = 50.0
MAX_CAPITAL_USD = 10_000.0

# Trading fees (Binance futures taker)
TAKER_FEE_RATE = 0.0004  # 0.04%
MAKER_FEE_RATE = 0.0002  # 0.02%

# Short position stop-loss (liquidation protection)
# At 1x leverage, SHORT is liquidated at ~100% rise.
# Close at 80% rise to prevent forced liquidation.
SHORT_STOP_LOSS_PCT = 0.80   # close when price rises 80% from entry
# Expected loss per slot: PORTFOLIO_WEIGHT × SHORT_STOP_LOSS_PCT = 19% × 0.8 = 15.2%

# ============================================================
# Bayesian Gate (trade filter to reduce overtrading)
# ============================================================
BAYES_ALPHA0 = 1.0       # Beta prior alpha
BAYES_BETA0 = 1.0        # Beta prior beta (Beta(1,1) = uninformative)
BAYES_MIN_WIN_RATE = 0.55 # Minimum posterior win rate to trade
BAYES_EMA_DECAY = 0.1    # EMA decay for avg win/loss tracking
BAYES_MIN_OBS = 10       # Gate dormant until N outcomes observed


# ============================================================
# Regime Detection
# ============================================================
N_REGIMES = 3               # 2=bull/bear, 3=off/neutral/on, 4/5=finer
REGIME_SHORT_LB = 24        # BTC short-term return lookback (hours)
REGIME_LONG_LB = 168         # BTC long-term return lookback (7 days)
REGIME_VOL_LB = 72           # BTC realized volatility window
REGIME_BREADTH_LB = 24       # Market breadth lookback
# Regime-aware selection rules:
#   RISK_OFF (regime=0): block LONG baskets, prefer SHORT or CASH
#   NEUTRAL  (regime=1): allow all, standard thresholds
#   RISK_ON  (regime=2): allow all, LONG preferred
# Regime-aware selection rules:
#   Lowest regime  = highest SR bar (conservative)
#   Highest regime = lowest SR bar (aggressive)
# Auto-generated: linearly interpolate from 1.5 (risk_off) to 0.8 (risk_on)
def _gen_sr_mult(n):
    if n == 1:
        return {0: 1.0}
    return {i: round(1.5 - (1.5 - 0.8) * i / (n - 1), 3) for i in range(n)}
REGIME_SR_MULTIPLIER = _gen_sr_mult(N_REGIMES)

# ============================================================
# Data Caching
# ============================================================
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ============================================================
# Logging
# ============================================================
LOG_LEVEL = "INFO"
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
