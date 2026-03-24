"""
Market Regime Detector
========================
Classifies market state from BTC price + alt market breadth.
All features use ONLY past data (no look-ahead).

Features:
  1. btc_ret_short: BTC return over last 24h (momentum)
  2. btc_ret_long:  BTC return over last 168h/7d (trend)
  3. btc_rvol:      BTC realized volatility 72h (risk)
  4. breadth:       % of alts with positive 24h return (participation)

Composite score:
  score = btc_ret_short_z + 0.5 * btc_ret_long_z + breadth_z - rvol_z

Regime classification via expanding percentile rank:
  rank in [0, 1/N)           -> regime 0 (RISK_OFF)
  rank in [1/N, 2/N)         -> regime 1
  ...
  rank in [(N-1)/N, 1]       -> regime N-1 (RISK_ON)

This adapts to N_REGIMES = 2,3,4,5 etc.
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

REGIME_NAMES_DEFAULT = {
    2: {0: "RISK_OFF", 1: "RISK_ON"},
    3: {0: "RISK_OFF", 1: "NEUTRAL", 2: "RISK_ON"},
    4: {0: "BEAR", 1: "CAUTION", 2: "NEUTRAL", 3: "BULL"},
    5: {0: "BEAR", 1: "RISK_OFF", 2: "NEUTRAL", 3: "RISK_ON", 4: "BULL"},
}


class RegimeDetector:
    """
    Market regime classifier.

    Uses BTC OHLCV + alt universe data to classify each hour
    into one of N regimes. Regime 0 = most bearish, N-1 = most bullish.
    """

    def __init__(
        self,
        n_regimes: int = config.N_REGIMES,
        short_lb: int = config.REGIME_SHORT_LB,
        long_lb: int = config.REGIME_LONG_LB,
        vol_lb: int = config.REGIME_VOL_LB,
        breadth_lb: int = config.REGIME_BREADTH_LB,
    ):
        self.n_regimes = n_regimes
        self.short_lb = short_lb
        self.long_lb = long_lb
        self.vol_lb = vol_lb
        self.breadth_lb = breadth_lb
        self.names = REGIME_NAMES_DEFAULT.get(
            n_regimes,
            {i: f"R{i}" for i in range(n_regimes)},
        )

    def regime_name(self, r: int) -> str:
        return self.names.get(r, f"R{r}")

    def is_risk_off(self, r: int) -> bool:
        """Bottom regime(s) = risk off."""
        return r == 0

    def is_risk_on(self, r: int) -> bool:
        """Top regime(s) = risk on."""
        return r == self.n_regimes - 1

    # ----------------------------------------------------------
    # Compute regime for all hours (pre-computation)
    # ----------------------------------------------------------
    def classify_series(
        self,
        btc_1h: pd.DataFrame,
        all_data: Dict[str, Dict[str, pd.DataFrame]],
        common_index: pd.DatetimeIndex,
    ) -> pd.Series:
        """
        Returns pd.Series(int) indexed by common_index.
        Each value in [0, n_regimes-1].
        Uses only data available at each time t (no look-ahead).
        """
        logger.info("Computing regime series...")

        # ---- Feature 1: BTC short return (24h) ----
        btc_close = btc_1h["close"].astype(float).reindex(common_index, method="ffill")
        btc_ret_s = btc_close.pct_change(periods=self.short_lb)

        # ---- Feature 2: BTC long return (168h) ----
        btc_ret_l = btc_close.pct_change(periods=self.long_lb)

        # ---- Feature 3: BTC realized volatility (72h) ----
        btc_hourly_ret = btc_close.pct_change()
        btc_rvol = btc_hourly_ret.rolling(
            self.vol_lb, min_periods=self.vol_lb // 2
        ).std() * np.sqrt(24 * 365)  # annualized

        # ---- Feature 4: Market breadth ----
        # % of alts with positive return over breadth lookback
        breadth = self._compute_breadth(all_data, common_index)

        # ---- Z-scores (expanding, no look-ahead) ----
        def expanding_z(s):
            em = s.expanding(min_periods=max(48, self.long_lb)).mean()
            es = s.expanding(min_periods=max(48, self.long_lb)).std()
            return ((s - em) / es.replace(0, np.nan)).fillna(0)

        z_ret_s = expanding_z(btc_ret_s)
        z_ret_l = expanding_z(btc_ret_l)
        z_rvol = expanding_z(btc_rvol)
        z_breadth = expanding_z(breadth)

        # ---- Composite score ----
        # Positive = bullish (high returns, high breadth, low vol)
        composite = z_ret_s + 0.5 * z_ret_l + z_breadth - z_rvol

        # ---- Expanding percentile rank -> regime ----
        rank = composite.expanding(min_periods=max(48, self.long_lb)).rank(pct=True)
        raw_regime = (rank * self.n_regimes).clip(0, self.n_regimes - 0.01)
        # Fill NaN with neutral before int conversion
        neutral = self.n_regimes // 2
        regime = raw_regime.fillna(neutral).astype(int)

        # Log regime distribution
        counts = regime.value_counts().sort_index()
        total = len(regime)
        parts = []
        for r in range(self.n_regimes):
            c = counts.get(r, 0)
            parts.append(f"{self.regime_name(r)}={c}({c/total:.0%})")
        logger.info(f"  Regime dist: {', '.join(parts)}")

        return regime

    def _compute_breadth(
        self,
        all_data: Dict[str, Dict[str, pd.DataFrame]],
        common_index: pd.DatetimeIndex,
    ) -> pd.Series:
        """% of alts with positive return over breadth_lb hours."""
        pos_counts = pd.Series(0.0, index=common_index)
        total_counts = pd.Series(0.0, index=common_index)

        for symbol, tf_data in all_data.items():
            if "1h" not in tf_data:
                continue
            close = tf_data["1h"]["close"].astype(float).reindex(
                common_index, method="ffill"
            )
            ret = close.pct_change(periods=self.breadth_lb)
            valid = ret.notna()
            positive = (ret > 0) & valid
            pos_counts += positive.astype(float)
            total_counts += valid.astype(float)

        breadth = pos_counts / total_counts.replace(0, np.nan)
        return breadth.fillna(0.5)  # neutral default
