"""
Signal Calculator (Speculative Only)
=======================================
Score functions for trend/momentum strategies:

Volume (V):
  vol_ratio        : vol / mean(vol)
  vol_momentum     : pct_change(rolling vol)

Price (Close):
  rsi              : RSI(close) / 100  (normalized 0-1)
  price_momentum   : pct_change(close, lookback)

Mixed (Price + Volume):
  taker_buy_ratio  : rolling_mean(taker_buy / total_vol)
  obv_ratio        : OBV_SMA(fast) / OBV_SMA(slow)

External:
  btc_dom_change   : -pct_change(BTC.D)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from strategy.generator import StrategyDef

logger = logging.getLogger(__name__)


class SignalCalculator:
    """Compute signals via single-variable scores + dual thresholds."""

    def compute(
        self,
        strategy: StrategyDef,
        ohlcv: pd.DataFrame,
        btc_dom: Optional[pd.DataFrame] = None,
        funding_rates: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        params = strategy.params_dict()

        try:
            score = self._compute_score(strategy, ohlcv, btc_dom)
            if score is None:
                return pd.Series(0, index=ohlcv.index)

            t_l = params["t_l"]
            t_s = params["t_s"]
            signal = pd.Series(0, index=score.index, dtype=int)
            signal[score >= t_l] = 1
            signal[score < t_s] = -1
            return signal

        except Exception as e:
            logger.debug(f"Signal error for {strategy.name}: {e}")
            return pd.Series(0, index=ohlcv.index)

    def _compute_score(self, strategy, ohlcv, btc_dom):
        p = strategy.params_dict()
        t = strategy.strategy_type
        try:
            if t == "vol_ratio":
                return self._vol_ratio(ohlcv, p)
            elif t == "vol_momentum":
                return self._vol_momentum(ohlcv, p)
            elif t == "rsi":
                return self._rsi(ohlcv, p)
            elif t == "price_momentum":
                return self._price_momentum(ohlcv, p)
            elif t == "taker_buy_ratio":
                return self._taker_buy_ratio(ohlcv, p)
            elif t == "obv_ratio":
                return self._obv_ratio(ohlcv, p)
            elif t == "btc_dom_change":
                return self._btc_dom_change(ohlcv, btc_dom, p)
            return None
        except Exception as e:
            logger.debug(f"Score error {strategy.name}: {e}")
            return None

    # ===== Volume (V) =====

    def _vol_ratio(self, df, p):
        n = self._n(df, p["lookback"])
        vol = df["volume_quote"].astype(float)
        rm = vol.rolling(n, min_periods=max(3, n // 2)).mean()
        return vol / rm.replace(0, np.nan)

    def _vol_momentum(self, df, p):
        n = self._n(df, p["lookback"])
        half = max(1, n // 2)
        vol = df["volume_quote"].astype(float)
        sma = vol.rolling(n, min_periods=max(3, n // 2)).mean()
        return sma.pct_change(periods=half, fill_method=None)

    # ===== Price (C) =====

    def _rsi(self, df, p):
        n = self._n(df, p["lookback"])
        close = df["close"].astype(float)
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(n, min_periods=max(3, n // 2)).mean()
        avg_loss = loss.rolling(n, min_periods=max(3, n // 2)).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 1.0 - 1.0 / (1.0 + rs)

    def _price_momentum(self, df, p):
        n = self._n(df, p["lookback"])
        close = df["close"].astype(float)
        return close.pct_change(periods=n, fill_method=None)

    # ===== Mixed (Price + Volume) =====

    def _taker_buy_ratio(self, df, p):
        n = self._n(df, p["lookback"])
        tb = df["taker_buy_volume"].astype(float)
        tv = df["volume"].astype(float)
        ratio = tb / tv.replace(0, np.nan)
        return ratio.rolling(n, min_periods=max(3, n // 2)).mean()

    def _obv_ratio(self, df, p):
        nf = self._n(df, p["fast"])
        ns = self._n(df, p["slow"])
        close = df["close"].astype(float)
        vol = df["volume_quote"].astype(float)
        direction = np.sign(close.diff())
        obv = (vol * direction).cumsum()
        f = obv.rolling(nf, min_periods=max(2, nf // 2)).mean()
        s = obv.rolling(ns, min_periods=max(3, ns // 2)).mean()
        return f / s.replace(0, np.nan)

    # ===== External =====

    def _btc_dom_change(self, df, btc_dom, p):
        if btc_dom is None or len(btc_dom) == 0:
            return None
        dom = btc_dom["btc_dominance"].reindex(df.index, method="ffill")
        return -dom.pct_change(periods=p["lookback"], fill_method=None)

    # ===== Helper =====

    @staticmethod
    def _n(df, hours):
        if len(df) < 2:
            return max(1, hours)
        td = df.index.to_series().diff().dropna()
        if len(td) == 0:
            return max(1, hours)
        med_h = td.median().total_seconds() / 3600
        if med_h <= 0:
            return max(1, hours)
        return max(1, int(round(hours / med_h)))
