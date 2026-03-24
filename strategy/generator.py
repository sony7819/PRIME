"""
Strategy Generator (Speculative Only)
=======================================
Trend-following & momentum strategies only.
Range/mean-reversion/funding-arb removed.

Kept:
  Volume (V):     vol_ratio, vol_momentum
  Price (C):      rsi, price_momentum
  Mixed (V+C):    taker_buy_ratio, obv_ratio
  External:       btc_dom_change
"""

import itertools
import logging
from dataclasses import dataclass
from typing import List, Dict, Any

import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StrategyDef:
    """Immutable definition of a single quant strategy."""
    strategy_type: str
    params: tuple
    timeframe: str
    name: str

    def params_dict(self) -> Dict[str, Any]:
        return dict(self.params)


# ================================================================
# Threshold grids per strategy type
# ================================================================
THRESHOLD_GRIDS = {
    # vol_ratio: current_vol / mean(vol). High=surge, Low=drought
    "vol_ratio": {
        "t_l": [1.5, 2.0, 3.0],
        "t_s": [0.3, 0.5, 0.7],
    },
    # vol_momentum: pct_change of rolling vol. Pos=accel, Neg=decel
    "vol_momentum": {
        "t_l": [0.1, 0.3, 0.5],
        "t_s": [-0.5, -0.3, -0.1],
    },
    # rsi: RSI/100 in [0,1]. High=strong momentum, Low=weak
    "rsi": {
        "t_l": [0.60, 0.65, 0.70],
        "t_s": [0.30, 0.35, 0.40],
    },
    # price_momentum: pct_change(close, lb). Pos=uptrend, Neg=downtrend
    "price_momentum": {
        "t_l": [0.01, 0.03, 0.05],
        "t_s": [-0.05, -0.03, -0.01],
    },
    # taker_buy_ratio: buy_vol/total_vol. >0.5=buy pressure, <0.5=sell
    "taker_buy_ratio": {
        "t_l": [0.52, 0.55, 0.58],
        "t_s": [0.42, 0.45, 0.48],
    },
    # obv_ratio: OBV_SMA(fast)/OBV_SMA(slow). >1=bullish, <1=bearish
    "obv_ratio": {
        "t_l": [1.02, 1.05],
        "t_s": [0.95, 0.98],
    },
    # btc_dom_change: -pct_change(BTC.D). Pos=alt bullish, Neg=alt bearish
    "btc_dom_change": {
        "t_l": [0.002, 0.005, 0.01],
        "t_s": [-0.01, -0.005, -0.002],
    },
}


class StrategyGenerator:
    """Generates speculative strategy pool."""

    def __init__(self, sp: config.StrategyParams = config.STRATEGY_PARAMS):
        self.sp = sp

    def generate_all(
        self,
        timeframes: List[str] = None,
    ) -> List[StrategyDef]:
        if timeframes is None:
            timeframes = config.TIMEFRAMES

        strategies = []
        # Volume
        strategies.extend(self._gen_vol_ratio(timeframes))
        strategies.extend(self._gen_vol_momentum(timeframes))
        # Price (Close) - momentum/trend
        strategies.extend(self._gen_rsi(timeframes))
        strategies.extend(self._gen_price_momentum(timeframes))
        # Mixed
        strategies.extend(self._gen_taker_buy_ratio(timeframes))
        strategies.extend(self._gen_obv_ratio(timeframes))
        # External
        strategies.extend(self._gen_btc_dom_change(timeframes))

        logger.info(f"Generated {len(strategies)} speculative strategies")

        cats = {
            "Volume(V)": {"vol_ratio", "vol_momentum"},
            "Price(C)": {"rsi", "price_momentum"},
            "Mixed(V+C)": {"taker_buy_ratio", "obv_ratio"},
            "External": {"btc_dom_change"},
        }
        for cat, types in cats.items():
            cnt = sum(1 for s in strategies if s.strategy_type in types)
            pct = cnt / max(1, len(strategies)) * 100
            logger.info(f"  {cat:12s}: {cnt:4d} ({pct:.0f}%)")

        return strategies

    # ====== Volume ======

    def _gen_vol_ratio(self, tfs):
        grid = THRESHOLD_GRIDS["vol_ratio"]
        return self._gen_simple("vol_ratio", self.sp.vol_ratio_lookbacks, tfs, grid, "VR")

    def _gen_vol_momentum(self, tfs):
        grid = THRESHOLD_GRIDS["vol_momentum"]
        return self._gen_simple("vol_momentum", self.sp.vol_momentum_lookbacks, tfs, grid, "VM")

    # ====== Price (Close) ======

    def _gen_rsi(self, tfs):
        grid = THRESHOLD_GRIDS["rsi"]
        return self._gen_simple("rsi", self.sp.rsi_lookbacks, tfs, grid, "RSI")

    def _gen_price_momentum(self, tfs):
        grid = THRESHOLD_GRIDS["price_momentum"]
        return self._gen_simple("price_momentum", self.sp.price_momentum_lookbacks, tfs, grid, "PM")

    # ====== Mixed ======

    def _gen_taker_buy_ratio(self, tfs):
        grid = THRESHOLD_GRIDS["taker_buy_ratio"]
        return self._gen_simple("taker_buy_ratio", self.sp.taker_buy_lookbacks, tfs, grid, "TBR")

    def _gen_obv_ratio(self, tfs):
        grid = THRESHOLD_GRIDS["obv_ratio"]
        strats = []
        for tf in tfs:
            for fast, slow in itertools.product(
                self.sp.obv_fast_lookbacks, self.sp.obv_slow_lookbacks
            ):
                if fast >= slow:
                    continue
                if not self._valid_lookback(tf, slow):
                    continue
                for t_l, t_s in self._threshold_pairs(grid):
                    params = (("fast", fast), ("slow", slow), ("t_l", t_l), ("t_s", t_s))
                    name = f"OBV_{tf}_f{fast}_s{slow}_L{t_l}_S{t_s}"
                    strats.append(StrategyDef("obv_ratio", params, tf, name))
        return strats

    # ====== External ======

    def _gen_btc_dom_change(self, tfs):
        grid = THRESHOLD_GRIDS["btc_dom_change"]
        strats = []
        for lb in self.sp.btc_dom_lookbacks:
            for t_l, t_s in self._threshold_pairs(grid):
                params = (("lookback", lb), ("t_l", t_l), ("t_s", t_s))
                name = f"BTCD_lb{lb}_L{t_l}_S{t_s}"
                strats.append(StrategyDef("btc_dom_change", params, "1h", name))
        return strats

    # ====== Helpers ======

    def _gen_simple(self, stype, lookbacks, tfs, grid, prefix):
        strats = []
        for tf, lb in itertools.product(tfs, lookbacks):
            if not self._valid_lookback(tf, lb):
                continue
            for t_l, t_s in self._threshold_pairs(grid):
                params = (("lookback", lb), ("t_l", t_l), ("t_s", t_s))
                name = f"{prefix}_{tf}_lb{lb}_L{t_l}_S{t_s}"
                strats.append(StrategyDef(stype, params, tf, name))
        return strats

    @staticmethod
    def _threshold_pairs(grid: dict) -> list:
        return [(t_l, t_s) for t_l in grid["t_l"] for t_s in grid["t_s"] if t_l > t_s]

    @staticmethod
    def _valid_lookback(timeframe: str, lookback_hours: int) -> bool:
        tf_hours = {"1m": 1/60, "5m": 5/60, "30m": 0.5, "1h": 1, "1d": 24}
        tf_h = tf_hours.get(timeframe, 1)
        n_candles = lookback_hours / tf_h
        return 5 <= n_candles <= 2000
